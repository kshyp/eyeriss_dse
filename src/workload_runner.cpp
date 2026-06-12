#include "workload_runner.h"
#include <cmath>
#include <algorithm>

namespace accel_sim {

WorkloadRunner::WorkloadRunner(const ArchConfig& config) : config_(config) {}

std::vector<LayerSchedule> WorkloadRunner::generate_schedule() {
    std::vector<LayerSchedule> schedules;
    const auto& workloads = config_.workloads.empty()
                            ? std::vector<WorkloadConfig>{config_.workload}
                            : config_.workloads;
    for (const auto& wl : workloads) {
        schedules.push_back(schedule_for_workload(wl));
    }
    return schedules;
}

LayerSchedule WorkloadRunner::schedule_for_workload(const WorkloadConfig& wl) {
    if (wl.type == "conv2d") {
        return schedule_conv2d(wl);
    } else if (wl.type == "matmul") {
        return schedule_matmul(wl);
    } else if (wl.type == "depthwise_conv") {
        return schedule_depthwise_conv(wl);
    } else if (wl.type == "fc") {
        return schedule_fc(wl);
    } else if (wl.type == "max_pool2d") {
        return schedule_max_pool2d(wl);
    } else if (wl.type == "avg_pool2d") {
        return schedule_avg_pool2d(wl);
    } else if (wl.type == "relu") {
        return schedule_relu(wl);
    }
    return LayerSchedule();
}

int WorkloadRunner::bytes_per_element() const {
    return bytes_per_element(config_.pe_array.precision);
}

int WorkloadRunner::bytes_per_element(const std::string& precision) const {
    if (precision == "fp16" || precision == "int16") return 2;
    if (precision == "fp32" || precision == "int32") return 4;
    return 1;
}

LayerSchedule WorkloadRunner::schedule_conv2d(const WorkloadConfig& w) {
    int oh = (w.input_height + 2 * w.padding - w.kernel_size) / w.stride + 1;
    int ow = (w.input_width + 2 * w.padding - w.kernel_size) / w.stride + 1;

    int groups = std::max(1, w.groups);
    int ic_per_group = w.input_channels / groups;
    int oc_per_group = w.output_channels / groups;

    uint64_t total_ops = static_cast<uint64_t>(oh) * ow * w.kernel_size * w.kernel_size
                         * w.input_channels * w.output_channels * w.batch_size * 2 / groups;
    uint64_t total_input_bytes = static_cast<uint64_t>(w.batch_size) * w.input_height * w.input_width * w.input_channels;
    uint64_t total_weight_bytes = static_cast<uint64_t>(w.kernel_size) * w.kernel_size * w.input_channels * w.output_channels / groups;
    uint64_t total_output_bytes = static_cast<uint64_t>(w.batch_size) * oh * ow * w.output_channels;

    int bpe = bytes_per_element();
    int pe_count = config_.pe_array.rows * config_.pe_array.cols;

    LayerSchedule sched;
    sched.layer_name = "conv2d";
    sched.total_ops = total_ops;
    sched.total_input_bytes = total_input_bytes;
    sched.total_weight_bytes = total_weight_bytes;
    sched.total_output_bytes = total_output_bytes;
    sched.unique_input_bytes = total_input_bytes * bpe;
    sched.unique_weight_bytes = total_weight_bytes * bpe;
    sched.output_height = oh;
    sched.output_width = ow;
    sched.output_channels = w.output_channels;
    sched.input_channels = w.input_channels;
    sched.kernel_height = w.kernel_size;
    sched.kernel_width = w.kernel_size;
    sched.groups = groups;

    // ========================================================================
    // Balanced 2D tile-and-map scheduling.
    //
    // Real spatial accelerators tile the output into small blocks and map
    // them to PEs.  When there are more PEs than output channels, spatial
    // tiles are created within each channel so that every PE stays busy.
    //
    // Key insight: each PE should get >= 4 tiles so that round-robin
    // distribution keeps load imbalance below 25% (5:4 ratio).
    // ========================================================================

    int min_tiles = pe_count * 4;                       // target: 4 tiles per PE
    int tiles_per_channel = std::max(1, (min_tiles + w.output_channels - 1) / w.output_channels);
    tiles_per_channel = std::min(tiles_per_channel, oh); // don't make tiles smaller than 1 row
    int tile_h = (oh + tiles_per_channel - 1) / tiles_per_channel;
    int total_tiles = w.output_channels * tiles_per_channel;

    struct TileDesc {
        int c_start, c_end;
        int h_start, h_end;
    };
    std::vector<TileDesc> all_tiles;

    for (int c = 0; c < w.output_channels; ++c) {
        for (int t = 0; t < tiles_per_channel; ++t) {
            int h_start = t * tile_h;
            int h_end = std::min(h_start + tile_h, oh);
            if (h_start >= oh) continue;
            all_tiles.push_back({c, c + 1, h_start, h_end});
        }
    }

    // Distribute tiles round-robin across PEs.
    // Each TileDesc becomes an individual Tile so that the PE array can
    // execute them sequentially with per-tile L1 loads.
    int64_t l1_capacity = static_cast<int64_t>(config_.memory.l1_sram_kb) * 1024;
    if (l1_capacity <= 0) l1_capacity = 64 * 1024; // default 64KB

    for (int idx = 0; idx < static_cast<int>(all_tiles.size()); ++idx) {
        const auto& td = all_tiles[idx];
        int pe_id = idx % pe_count;
        int local_h = td.h_end - td.h_start;
        int local_oc = td.c_end - td.c_start;

        // Determine which group this output channel belongs to
        int group_id = td.c_start / oc_per_group;

        // Ops for this spatial strip
        uint64_t strip_ops = static_cast<uint64_t>(local_h) * ow * w.kernel_size * w.kernel_size
                             * ic_per_group * local_oc * w.batch_size * 2;

        // Input receptive field
        int receptive_h = local_h * w.stride + (w.kernel_size - 1) - 2 * w.padding;
        receptive_h = std::max(receptive_h, w.kernel_size);
        uint64_t strip_input_bytes = static_cast<uint64_t>(receptive_h) * w.input_width * ic_per_group * w.batch_size * bpe;

        // Weights for this strip
        uint64_t strip_weight_bytes = static_cast<uint64_t>(w.kernel_size) * w.kernel_size * ic_per_group * local_oc * bpe;

        // Output pixels
        uint64_t strip_output_bytes = static_cast<uint64_t>(local_h) * ow * local_oc * w.batch_size * bpe;

        uint64_t strip_total_bytes = strip_input_bytes + strip_weight_bytes + strip_output_bytes;

        // If the strip fits in L1, emit as one tile.
        // Otherwise, split along the spatial dimension into sub-strips.
        if (static_cast<int64_t>(strip_total_bytes) <= l1_capacity || local_h <= 1) {
            Tile tile;
            tile.pe_row = pe_id / config_.pe_array.cols;
            tile.pe_col = pe_id % config_.pe_array.cols;
            tile.ops = strip_ops;
            tile.input_bytes = strip_input_bytes;
            tile.weight_bytes = strip_weight_bytes;
            tile.output_bytes = strip_output_bytes;
            sched.tiles.push_back(tile);
        } else {
            int num_sub = static_cast<int>((strip_total_bytes + l1_capacity - 1) / l1_capacity);
            num_sub = std::max(num_sub, 2);
            int sub_h = std::max(1, local_h / num_sub);
            for (int s = 0; s < num_sub; ++s) {
                int sub_h_start = td.h_start + s * sub_h;
                int sub_h_end = (s == num_sub - 1) ? td.h_end : std::min(sub_h_start + sub_h, td.h_end);
                if (sub_h_start >= sub_h_end) continue;
                int sub_local_h = sub_h_end - sub_h_start;

                uint64_t sub_ops = static_cast<uint64_t>(sub_local_h) * ow * w.kernel_size * w.kernel_size
                                   * ic_per_group * local_oc * w.batch_size * 2;
                int sub_receptive_h = sub_local_h * w.stride + (w.kernel_size - 1) - 2 * w.padding;
                sub_receptive_h = std::max(sub_receptive_h, w.kernel_size);
                uint64_t sub_input = static_cast<uint64_t>(sub_receptive_h) * w.input_width * ic_per_group * w.batch_size * bpe;
                uint64_t sub_weight = strip_weight_bytes; // weights for local_oc channels
                uint64_t sub_output = static_cast<uint64_t>(sub_local_h) * ow * local_oc * w.batch_size * bpe;

                Tile tile;
                tile.pe_row = pe_id / config_.pe_array.cols;
                tile.pe_col = pe_id % config_.pe_array.cols;
                tile.ops = sub_ops;
                tile.input_bytes = sub_input;
                tile.weight_bytes = sub_weight;
                tile.output_bytes = sub_output;
                sched.tiles.push_back(tile);
            }
        }
    }

    return sched;
}

LayerSchedule WorkloadRunner::schedule_matmul(const WorkloadConfig& w) {
    uint64_t M = static_cast<uint64_t>(w.batch_size) * w.input_height * w.input_width;
    uint64_t N = w.output_channels;
    uint64_t K = w.input_channels;

    uint64_t total_ops = M * N * K * 2;
    uint64_t total_input_bytes = M * K;
    uint64_t total_weight_bytes = K * N;
    uint64_t total_output_bytes = M * N;

    int bpe = bytes_per_element();
    int pe_count = config_.pe_array.rows * config_.pe_array.cols;

    LayerSchedule sched;
    sched.layer_name = "matmul";
    sched.total_ops = total_ops;
    sched.total_input_bytes = total_input_bytes;
    sched.total_weight_bytes = total_weight_bytes;
    sched.total_output_bytes = total_output_bytes;
    sched.unique_input_bytes = total_input_bytes * bpe;
    sched.unique_weight_bytes = total_weight_bytes * bpe;
    sched.output_height = static_cast<int>(M);
    sched.output_width = static_cast<int>(N);
    sched.output_channels = static_cast<int>(N);
    sched.input_channels = static_cast<int>(K);
    sched.kernel_height = 1;
    sched.kernel_width = 1;
    sched.groups = 1;

    // Tile the M×N output matrix into roughly square blocks and distribute
    // across PEs.  We split M first (rows of output), then N if needed.
    int m_tiles = std::max(1, static_cast<int>(std::sqrt(static_cast<double>(pe_count * M) / N)));
    m_tiles = std::min(m_tiles, pe_count);
    m_tiles = std::min(m_tiles, static_cast<int>(M));

    int n_tiles = (pe_count + m_tiles - 1) / m_tiles;
    n_tiles = std::min(n_tiles, static_cast<int>(N));

    // Ensure we have enough tiles for all PEs
    while (m_tiles * n_tiles < pe_count && m_tiles < static_cast<int>(M)) {
        m_tiles++;
        n_tiles = (pe_count + m_tiles - 1) / m_tiles;
        n_tiles = std::min(n_tiles, static_cast<int>(N));
    }

    int tile_m = (M + m_tiles - 1) / m_tiles;
    int tile_n = (N + n_tiles - 1) / n_tiles;

    struct TileDesc {
        uint64_t m_start, m_end;
        uint64_t n_start, n_end;
    };
    std::vector<TileDesc> all_tiles;

    for (int mt = 0; mt < m_tiles; ++mt) {
        for (int nt = 0; nt < n_tiles; ++nt) {
            uint64_t m_start = mt * tile_m;
            uint64_t m_end = std::min(m_start + tile_m, M);
            uint64_t n_start = nt * tile_n;
            uint64_t n_end = std::min(n_start + tile_n, N);
            if (m_start >= M || n_start >= N) continue;
            all_tiles.push_back({m_start, m_end, n_start, n_end});
        }
    }

    // Distribute round-robin
    for (int pe_id = 0; pe_id < pe_count; ++pe_id) {
        Tile tile;
        tile.pe_row = pe_id / config_.pe_array.cols;
        tile.pe_col = pe_id % config_.pe_array.cols;
        tile.ops = 0;
        tile.input_bytes = 0;
        tile.weight_bytes = 0;
        tile.output_bytes = 0;

        for (int idx = pe_id; idx < static_cast<int>(all_tiles.size()); idx += pe_count) {
            const auto& td = all_tiles[idx];
            uint64_t local_m = td.m_end - td.m_start;
            uint64_t local_n = td.n_end - td.n_start;

            tile.ops += local_m * local_n * K * 2;
            tile.input_bytes += local_m * K * bpe;
            tile.weight_bytes += local_n * K * bpe;
            tile.output_bytes += local_m * local_n * bpe;
        }

        if (tile.ops > 0) {
            sched.tiles.push_back(tile);
        }
    }

    return sched;
}

LayerSchedule WorkloadRunner::schedule_depthwise_conv(const WorkloadConfig& w) {
    int oh = (w.input_height + 2 * w.padding - w.kernel_size) / w.stride + 1;
    int ow = (w.input_width + 2 * w.padding - w.kernel_size) / w.stride + 1;

    uint64_t total_ops = static_cast<uint64_t>(oh) * ow * w.kernel_size * w.kernel_size
                         * w.input_channels * w.batch_size * 2;
    uint64_t total_input_bytes = static_cast<uint64_t>(w.batch_size) * w.input_height * w.input_width * w.input_channels;
    uint64_t total_weight_bytes = static_cast<uint64_t>(w.kernel_size) * w.kernel_size * w.input_channels;
    uint64_t total_output_bytes = static_cast<uint64_t>(w.batch_size) * oh * ow * w.input_channels;

    int bpe = bytes_per_element();
    int pe_count = config_.pe_array.rows * config_.pe_array.cols;

    LayerSchedule sched;
    sched.layer_name = "depthwise_conv";
    sched.total_ops = total_ops;
    sched.total_input_bytes = total_input_bytes;
    sched.total_weight_bytes = total_weight_bytes;
    sched.total_output_bytes = total_output_bytes;
    sched.unique_input_bytes = total_input_bytes * bpe;
    sched.unique_weight_bytes = total_weight_bytes * bpe;
    sched.output_height = oh;
    sched.output_width = ow;
    sched.output_channels = w.input_channels;
    sched.input_channels = w.input_channels;
    sched.kernel_height = w.kernel_size;
    sched.kernel_width = w.kernel_size;
    sched.groups = w.input_channels;

    // Same tile-and-map strategy as conv2d: each channel is independent,
    // so we create spatial tiles within each channel and distribute.
    int tiles_per_channel = std::max(1, (pe_count + w.input_channels - 1) / w.input_channels);
    int tile_h = (oh + tiles_per_channel - 1) / tiles_per_channel;

    struct TileDesc {
        int ch;
        int h_start, h_end;
    };
    std::vector<TileDesc> all_tiles;

    for (int ch = 0; ch < w.input_channels; ++ch) {
        for (int t = 0; t < tiles_per_channel; ++t) {
            int h_start = t * tile_h;
            int h_end = std::min(h_start + tile_h, oh);
            if (h_start >= oh) continue;
            all_tiles.push_back({ch, h_start, h_end});
        }
    }

    for (int pe_id = 0; pe_id < pe_count; ++pe_id) {
        Tile tile;
        tile.pe_row = pe_id / config_.pe_array.cols;
        tile.pe_col = pe_id % config_.pe_array.cols;
        tile.ops = 0;
        tile.input_bytes = 0;
        tile.weight_bytes = 0;
        tile.output_bytes = 0;

        for (int idx = pe_id; idx < static_cast<int>(all_tiles.size()); idx += pe_count) {
            const auto& td = all_tiles[idx];
            int local_h = td.h_end - td.h_start;

            uint64_t strip_ops = static_cast<uint64_t>(local_h) * ow * w.kernel_size * w.kernel_size * w.batch_size * 2;
            tile.ops += strip_ops;

            int receptive_h = local_h * w.stride + (w.kernel_size - 1) - 2 * w.padding;
            receptive_h = std::max(receptive_h, w.kernel_size);
            tile.input_bytes += static_cast<uint64_t>(receptive_h) * w.input_width * bpe * w.batch_size;
            tile.weight_bytes += static_cast<uint64_t>(w.kernel_size) * w.kernel_size * bpe;
            tile.output_bytes += static_cast<uint64_t>(local_h) * ow * bpe * w.batch_size;
        }

        if (tile.ops > 0) {
            sched.tiles.push_back(tile);
        }
    }

    return sched;
}

LayerSchedule WorkloadRunner::schedule_fc(const WorkloadConfig& w) {
    uint64_t M = static_cast<uint64_t>(w.batch_size);
    uint64_t N = static_cast<uint64_t>(w.output_channels);
    uint64_t K = static_cast<uint64_t>(w.input_channels);

    uint64_t total_ops = M * N * K * 2;
    uint64_t total_input_bytes = M * K;
    uint64_t total_weight_bytes = K * N;
    uint64_t total_output_bytes = M * N;

    int bpe = bytes_per_element();
    int pe_count = config_.pe_array.rows * config_.pe_array.cols;

    LayerSchedule sched;
    sched.layer_name = "fc";
    sched.total_ops = total_ops;
    sched.total_input_bytes = total_input_bytes;
    sched.total_weight_bytes = total_weight_bytes;
    sched.total_output_bytes = total_output_bytes;
    sched.unique_input_bytes = total_input_bytes * bpe;
    sched.unique_weight_bytes = total_weight_bytes * bpe;
    sched.output_height = static_cast<int>(M);
    sched.output_width = static_cast<int>(N);
    sched.output_channels = static_cast<int>(N);
    sched.input_channels = static_cast<int>(K);
    sched.kernel_height = 1;
    sched.kernel_width = 1;
    sched.groups = 1;

    // Tile the M×N output into blocks and distribute round-robin.
    int m_tiles = std::max(1, static_cast<int>(std::sqrt(static_cast<double>(pe_count * M) / N)));
    m_tiles = std::min(m_tiles, pe_count);
    m_tiles = std::min(m_tiles, static_cast<int>(M));

    int n_tiles = (pe_count + m_tiles - 1) / m_tiles;
    n_tiles = std::min(n_tiles, static_cast<int>(N));

    while (m_tiles * n_tiles < pe_count && m_tiles < static_cast<int>(M)) {
        m_tiles++;
        n_tiles = (pe_count + m_tiles - 1) / m_tiles;
        n_tiles = std::min(n_tiles, static_cast<int>(N));
    }

    int tile_m = (static_cast<int>(M) + m_tiles - 1) / m_tiles;
    int tile_n = (static_cast<int>(N) + n_tiles - 1) / n_tiles;

    struct TileDesc {
        int m_start, m_end;
        int n_start, n_end;
    };
    std::vector<TileDesc> all_tiles;

    for (int mt = 0; mt < m_tiles; ++mt) {
        for (int nt = 0; nt < n_tiles; ++nt) {
            int m_start = mt * tile_m;
            int m_end = std::min(m_start + tile_m, static_cast<int>(M));
            int n_start = nt * tile_n;
            int n_end = std::min(n_start + tile_n, static_cast<int>(N));
            if (m_start >= static_cast<int>(M) || n_start >= static_cast<int>(N)) continue;
            all_tiles.push_back({m_start, m_end, n_start, n_end});
        }
    }

    for (int pe_id = 0; pe_id < pe_count; ++pe_id) {
        Tile tile;
        tile.pe_row = pe_id / config_.pe_array.cols;
        tile.pe_col = pe_id % config_.pe_array.cols;
        tile.ops = 0;
        tile.input_bytes = 0;
        tile.weight_bytes = 0;
        tile.output_bytes = 0;

        for (int idx = pe_id; idx < static_cast<int>(all_tiles.size()); idx += pe_count) {
            const auto& td = all_tiles[idx];
            int local_m = td.m_end - td.m_start;
            int local_n = td.n_end - td.n_start;

            tile.ops += static_cast<uint64_t>(local_m) * local_n * K * 2;
            tile.input_bytes += static_cast<uint64_t>(local_m) * K * bpe;
            tile.weight_bytes += static_cast<uint64_t>(local_n) * K * bpe;
            tile.output_bytes += static_cast<uint64_t>(local_m) * local_n * bpe;
        }

        if (tile.ops > 0) {
            sched.tiles.push_back(tile);
        }
    }

    return sched;
}

LayerSchedule WorkloadRunner::schedule_max_pool2d(const WorkloadConfig& w) {
    int oh = (w.input_height + 2 * w.padding - w.kernel_size) / w.stride + 1;
    int ow = (w.input_width + 2 * w.padding - w.kernel_size) / w.stride + 1;

    // Each output pixel needs kernel_size² comparisons.
    uint64_t total_ops = static_cast<uint64_t>(oh) * ow * w.kernel_size * w.kernel_size
                         * w.input_channels * w.batch_size;
    uint64_t total_input_bytes = static_cast<uint64_t>(w.batch_size) * w.input_height * w.input_width * w.input_channels;
    uint64_t total_output_bytes = static_cast<uint64_t>(w.batch_size) * oh * ow * w.input_channels;

    int bpe = bytes_per_element();
    int pe_count = config_.pe_array.rows * config_.pe_array.cols;

    LayerSchedule sched;
    sched.layer_name = "max_pool2d";
    sched.total_ops = total_ops;
    sched.total_input_bytes = total_input_bytes;
    sched.total_weight_bytes = 0;
    sched.total_output_bytes = total_output_bytes;
    sched.unique_input_bytes = total_input_bytes * bpe;
    sched.unique_weight_bytes = 0;
    sched.output_height = oh;
    sched.output_width = ow;
    sched.output_channels = w.input_channels;
    sched.input_channels = w.input_channels;
    sched.kernel_height = w.kernel_size;
    sched.kernel_width = w.kernel_size;
    sched.groups = 1;
    sched.output_height = oh;
    sched.output_width = ow;
    sched.output_channels = w.input_channels;
    sched.input_channels = w.input_channels;
    sched.kernel_height = w.kernel_size;
    sched.kernel_width = w.kernel_size;
    sched.groups = 1;

    // Tile along output height and channels.
    int tiles_per_channel = std::max(1, (pe_count + w.input_channels - 1) / w.input_channels);
    int tile_h = (oh + tiles_per_channel - 1) / tiles_per_channel;

    struct TileDesc {
        int ch;
        int h_start, h_end;
    };
    std::vector<TileDesc> all_tiles;

    for (int ch = 0; ch < w.input_channels; ++ch) {
        for (int t = 0; t < tiles_per_channel; ++t) {
            int h_start = t * tile_h;
            int h_end = std::min(h_start + tile_h, oh);
            if (h_start >= oh) continue;
            all_tiles.push_back({ch, h_start, h_end});
        }
    }

    for (int pe_id = 0; pe_id < pe_count; ++pe_id) {
        Tile tile;
        tile.pe_row = pe_id / config_.pe_array.cols;
        tile.pe_col = pe_id % config_.pe_array.cols;
        tile.ops = 0;
        tile.input_bytes = 0;
        tile.weight_bytes = 0;
        tile.output_bytes = 0;

        for (int idx = pe_id; idx < static_cast<int>(all_tiles.size()); idx += pe_count) {
            const auto& td = all_tiles[idx];
            int local_h = td.h_end - td.h_start;

            tile.ops += static_cast<uint64_t>(local_h) * ow * w.kernel_size * w.kernel_size * w.batch_size;

            int receptive_h = local_h * w.stride + (w.kernel_size - 1) - 2 * w.padding;
            receptive_h = std::max(receptive_h, w.kernel_size);
            tile.input_bytes += static_cast<uint64_t>(receptive_h) * w.input_width * bpe * w.batch_size;
            tile.output_bytes += static_cast<uint64_t>(local_h) * ow * bpe * w.batch_size;
        }

        if (tile.ops > 0) {
            sched.tiles.push_back(tile);
        }
    }

    return sched;
}

LayerSchedule WorkloadRunner::schedule_avg_pool2d(const WorkloadConfig& w) {
    // AvgPool has the same shape and tiling as MaxPool.
    // Ops: kernel_size² additions + 1 division per output pixel.
    LayerSchedule sched = schedule_max_pool2d(w);
    sched.layer_name = "avg_pool2d";
    // Add one extra op per output pixel for the division.
    int bpe = bytes_per_element();
    uint64_t output_pixels = sched.total_output_bytes / bpe;
    sched.total_ops += output_pixels;
    for (auto& tile : sched.tiles) {
        uint64_t tile_outputs = tile.output_bytes / bpe;
        tile.ops += tile_outputs;
    }
    return sched;
}

LayerSchedule WorkloadRunner::schedule_relu(const WorkloadConfig& w) {
    // ReLU is element-wise: output shape = input shape.
    // Ops: 1 comparison per element.
    uint64_t total_elements = static_cast<uint64_t>(w.batch_size) * w.input_channels * w.input_height * w.input_width;
    uint64_t total_ops = total_elements;  // 1 compare per element
    uint64_t total_bytes = total_elements;

    int bpe = bytes_per_element();
    int pe_count = config_.pe_array.rows * config_.pe_array.cols;

    LayerSchedule sched;
    sched.layer_name = "relu";
    sched.total_ops = total_ops;
    sched.total_input_bytes = total_bytes;
    sched.total_weight_bytes = 0;
    sched.total_output_bytes = total_bytes;
    sched.unique_input_bytes = total_bytes * bpe;
    sched.unique_weight_bytes = 0;
    sched.output_height = w.input_height;
    sched.output_width = w.input_width;
    sched.output_channels = w.input_channels;
    sched.input_channels = w.input_channels;
    sched.kernel_height = 1;
    sched.kernel_width = 1;
    sched.groups = 1;
    sched.output_height = w.input_height;
    sched.output_width = w.input_width;
    sched.output_channels = w.input_channels;
    sched.input_channels = w.input_channels;
    sched.kernel_height = 1;
    sched.kernel_width = 1;
    sched.groups = 1;

    // Tile along height and channels.
    int tiles_per_channel = std::max(1, (pe_count + w.input_channels - 1) / w.input_channels);
    int tile_h = (w.input_height + tiles_per_channel - 1) / tiles_per_channel;

    struct TileDesc {
        int ch;
        int h_start, h_end;
    };
    std::vector<TileDesc> all_tiles;

    for (int ch = 0; ch < w.input_channels; ++ch) {
        for (int t = 0; t < tiles_per_channel; ++t) {
            int h_start = t * tile_h;
            int h_end = std::min(h_start + tile_h, w.input_height);
            if (h_start >= w.input_height) continue;
            all_tiles.push_back({ch, h_start, h_end});
        }
    }

    for (int pe_id = 0; pe_id < pe_count; ++pe_id) {
        Tile tile;
        tile.pe_row = pe_id / config_.pe_array.cols;
        tile.pe_col = pe_id % config_.pe_array.cols;
        tile.ops = 0;
        tile.input_bytes = 0;
        tile.weight_bytes = 0;
        tile.output_bytes = 0;

        for (int idx = pe_id; idx < static_cast<int>(all_tiles.size()); idx += pe_count) {
            const auto& td = all_tiles[idx];
            int local_h = td.h_end - td.h_start;

            tile.ops += static_cast<uint64_t>(local_h) * w.input_width * w.batch_size;
            tile.input_bytes += static_cast<uint64_t>(local_h) * w.input_width * bpe * w.batch_size;
            tile.output_bytes += static_cast<uint64_t>(local_h) * w.input_width * bpe * w.batch_size;
        }

        if (tile.ops > 0) {
            sched.tiles.push_back(tile);
        }
    }

    return sched;
}

} // namespace accel_sim
