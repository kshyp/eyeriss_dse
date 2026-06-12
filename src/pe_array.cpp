#include "pe_array.h"
#include <algorithm>
#include <cmath>

namespace accel_sim {

PEArray::PEArray(sc_core::sc_module_name name, const PEArrayConfig& config)
    : sc_core::sc_module(name), socket("socket"), config_(config) {}

double PEArray::get_pj_per_op() const {
    if (config_.pj_per_op > 0.0) return config_.pj_per_op;
    if (config_.precision == "int8") return 0.1;
    if (config_.precision == "int16") return 0.3;
    if (config_.precision == "fp16") return 0.5;
    if (config_.precision == "fp32") return 1.0;
    return 0.1;
}

sc_core::sc_time PEArray::compute_tile_compute_time(const Tile& tile) const {
    uint64_t tile_compute_cycles = 0;
    if (tile.ops > 0) {
        uint64_t pe_count = static_cast<uint64_t>(config_.rows) * config_.cols;
        uint64_t peak_ops_per_cycle = pe_count * static_cast<uint64_t>(config_.ops_per_cycle);
        tile_compute_cycles = (tile.ops + peak_ops_per_cycle - 1) / peak_ops_per_cycle;
    }
    return sc_core::sc_time(tile_compute_cycles * ns_per_cycle(), sc_core::SC_NS);
}

sc_core::sc_time PEArray::do_b_transport_read(uint64_t bytes) {
    if (bytes == 0) return sc_core::SC_ZERO_TIME;
    std::vector<unsigned char> buffer(bytes, 0);
    tlm::tlm_generic_payload txn;
    txn.set_command(tlm::TLM_READ_COMMAND);
    txn.set_address(0);
    txn.set_data_ptr(buffer.data());
    txn.set_data_length(static_cast<unsigned int>(bytes));
    txn.set_response_status(tlm::TLM_INCOMPLETE_RESPONSE);
    sc_core::sc_time delay = sc_core::SC_ZERO_TIME;
    socket->b_transport(txn, delay);
    return delay;
}

sc_core::sc_time PEArray::do_b_transport_write(uint64_t bytes) {
    if (bytes == 0) return sc_core::SC_ZERO_TIME;
    std::vector<unsigned char> buffer(bytes, 0);
    tlm::tlm_generic_payload txn;
    txn.set_command(tlm::TLM_WRITE_COMMAND);
    txn.set_address(0);
    txn.set_data_ptr(buffer.data());
    txn.set_data_length(static_cast<unsigned int>(bytes));
    txn.set_response_status(tlm::TLM_INCOMPLETE_RESPONSE);
    sc_core::sc_time delay = sc_core::SC_ZERO_TIME;
    socket->b_transport(txn, delay);
    return delay;
}

void PEArray::process_tile(const Tile& tile) {
    // --- Read phase: input + weights ---
    unsigned int read_len = static_cast<unsigned int>(tile.input_bytes + tile.weight_bytes);
    if (read_len > 0) {
        std::vector<unsigned char> read_buffer(read_len, 0);
        tlm::tlm_generic_payload read_txn;
        read_txn.set_command(tlm::TLM_READ_COMMAND);
        uint64_t addr = (static_cast<uint64_t>(tile.pe_row) << 48)
                      | (static_cast<uint64_t>(tile.pe_col) << 32)
                      | (0ULL << 16) | 0ULL;
        read_txn.set_address(addr);
        read_txn.set_data_ptr(read_buffer.data());
        read_txn.set_data_length(read_len);
        read_txn.set_response_status(tlm::TLM_INCOMPLETE_RESPONSE);
        
        sc_core::sc_time read_delay = sc_core::SC_ZERO_TIME;
        socket->b_transport(read_txn, read_delay);
        sc_core::wait(read_delay);
        
        total_stall_cycles_ += static_cast<uint64_t>(read_delay.to_seconds() * 1e9);
    }
    
    // --- Compute phase ---
    uint64_t tile_compute_cycles = 0;
    if (tile.ops > 0) {
        uint64_t pe_count = static_cast<uint64_t>(config_.rows) * config_.cols;
        uint64_t peak_ops_per_cycle = pe_count * static_cast<uint64_t>(config_.ops_per_cycle);
        tile_compute_cycles = (tile.ops + peak_ops_per_cycle - 1) / peak_ops_per_cycle;
    }
    
    sc_core::sc_time compute_time(tile_compute_cycles * ns_per_cycle(), sc_core::SC_NS);
    sc_core::wait(compute_time);
    
    total_compute_cycles_ += tile_compute_cycles;
    total_ops_ += tile.ops;
    compute_energy_mj_ += static_cast<double>(tile.ops) * get_pj_per_op() / 1e9;
    ++tiles_processed_;
    
    // --- Write phase: outputs ---
    unsigned int write_len = static_cast<unsigned int>(tile.output_bytes);
    if (write_len > 0) {
        std::vector<unsigned char> write_buffer(write_len, 0);
        tlm::tlm_generic_payload write_txn;
        write_txn.set_command(tlm::TLM_WRITE_COMMAND);
        uint64_t addr = (static_cast<uint64_t>(tile.pe_row) << 48)
                      | (static_cast<uint64_t>(tile.pe_col) << 32)
                      | (0ULL << 16) | 0ULL;
        write_txn.set_address(addr);
        write_txn.set_data_ptr(write_buffer.data());
        write_txn.set_data_length(write_len);
        write_txn.set_response_status(tlm::TLM_INCOMPLETE_RESPONSE);
        
        sc_core::sc_time write_delay = sc_core::SC_ZERO_TIME;
        socket->b_transport(write_txn, write_delay);
        sc_core::wait(write_delay);
        
        total_stall_cycles_ += static_cast<uint64_t>(write_delay.to_seconds() * 1e9);
    }
}

void PEArray::process_schedule(const LayerSchedule& schedule) {
    // ========================================================================
    // Phase A: Load unique input + weight data from DRAM into the shared L2
    // global buffer once per layer.  This is the only DRAM traffic for the
    // layer; every PE reads its slice from L2 afterwards.
    // ========================================================================
    uint64_t unique_read_bytes = schedule.unique_input_bytes + schedule.unique_weight_bytes;
    if (unique_read_bytes > 0) {
        sc_core::sc_time dram_delay = do_b_transport_read(unique_read_bytes);
        sc_core::wait(dram_delay);
        total_stall_cycles_ += static_cast<uint64_t>(dram_delay.to_seconds() * 1e9);
    }

    // ========================================================================
    // Phase A.5: GLB → PE ramp-up penalty.
    // Weights (and optionally inputs) must be broadcast from the shared L2 / GLB
    // into each PE's L1 scratchpad before compute can begin.  Real spatial
    // accelerators (Eyeriss, TPU, etc.) spend non-zero time on this step.
    // ========================================================================
    int broadcast_bw = mem_config_.glb_broadcast_bw_gbps > 0
                       ? mem_config_.glb_broadcast_bw_gbps
                       : mem_config_.sram_bw_gbps;
    double rampup_ns = 0.0;
    if (schedule.unique_weight_bytes > 0 && broadcast_bw > 0) {
        rampup_ns += static_cast<double>(schedule.unique_weight_bytes)
                     / static_cast<double>(broadcast_bw);
    }
    // Add a small per-PE wakeup / configuration overhead.
    // Control is typically broadcast across the array, so the overhead scales
    // with the array dimension rather than the total PE count.
    int pe_count = config_.rows * config_.cols;
    int array_dim = std::max(config_.rows, config_.cols);
    rampup_ns += static_cast<double>(array_dim)
                 * static_cast<double>(mem_config_.l1_latency_cycles)
                 * ns_per_cycle();
    if (rampup_ns > 0.0) {
        sc_core::sc_time rampup_time(rampup_ns, sc_core::SC_NS);
        sc_core::wait(rampup_time);
        total_stall_cycles_ += static_cast<uint64_t>(rampup_ns);
    }

    // ========================================================================
    // Phase B: Execute the layer.
    //
    // Tile-stationary: PEs execute independent tiles in parallel.
    // Row-stationary:  The entire array cooperates on passes, with per-pass
    //                   setup overhead (weight load + control).
    // ========================================================================

    // L2 bandwidth term (used by both dataflow paths).
    double l2_ns_per_byte = 1.0 / std::max(static_cast<double>(mem_config_.sram_bw_gbps), 1.0);

    if (config_.dataflow_type == "row_stationary" && schedule.output_channels > 0) {
        // ------------------------------------------------------------------
        // Row-stationary execution model
        // ------------------------------------------------------------------
        int kh = schedule.kernel_height > 0 ? schedule.kernel_height : 1;
        int oc = schedule.output_channels;
        int oh = schedule.output_height;
        int ow = schedule.output_width;
        int groups = std::max(1, schedule.groups);
        int oc_per_group = oc / groups;

        // How many channels can we map simultaneously?
        // Each channel needs kh rows (one per filter row).
        // If kh <= pe_rows, we can stack multiple channels vertically.
        int channels_per_pass;
        if (kh <= config_.rows) {
            int channels_per_column = config_.rows / kh;
            channels_per_pass = config_.cols * channels_per_column;
        } else {
            int cols_per_channel = (kh + config_.rows - 1) / config_.rows;
            channels_per_pass = std::max(1, config_.cols / cols_per_channel);
        }
        // Total passes to map all output channels across the array.
        // Channels from different groups can be mapped together spatially,
        // so we divide total output channels by channels_per_pass.
        int num_passes = (oc + channels_per_pass - 1) / channels_per_pass;
        int active_pe_count = std::min(config_.rows * config_.cols, channels_per_pass * kh);

        uint64_t pass_ops = (schedule.total_ops + static_cast<uint64_t>(num_passes) - 1)
                            / static_cast<uint64_t>(num_passes);
        uint64_t pass_compute_cycles = 0;
        if (pass_ops > 0 && active_pe_count > 0) {
            pass_compute_cycles = (pass_ops + static_cast<uint64_t>(active_pe_count) * static_cast<uint64_t>(config_.ops_per_cycle) - 1)
                                  / (static_cast<uint64_t>(active_pe_count) * static_cast<uint64_t>(config_.ops_per_cycle));
        }
        // Apply control overhead to the compute cycles.
        uint64_t overhead_cycles = static_cast<uint64_t>(
            std::ceil(static_cast<double>(pass_compute_cycles) * config_.control_overhead_pct));
        pass_compute_cycles += overhead_cycles;
        sc_core::sc_time pass_compute_time(pass_compute_cycles * ns_per_cycle(), sc_core::SC_NS);

        // Per-pass setup: load weights for this pass + fixed control overhead.
        double pass_setup_ns = 0.0;
        if (schedule.unique_weight_bytes > 0 && broadcast_bw > 0 && num_passes > 0) {
            uint64_t pass_weight_bytes = schedule.unique_weight_bytes / static_cast<uint64_t>(num_passes);
            pass_setup_ns += static_cast<double>(pass_weight_bytes) / static_cast<double>(broadcast_bw);
        }
        pass_setup_ns += static_cast<double>(config_.pass_control_cycles) * ns_per_cycle();

        // Total layer time = num_passes * (compute + setup)
        double layer_ns = static_cast<double>(num_passes)
                          * (pass_compute_time.to_seconds() * 1e9 + pass_setup_ns);
        sc_core::sc_time layer_time(layer_ns, sc_core::SC_NS);
        sc_core::wait(layer_time);

        total_compute_cycles_ += pass_compute_cycles * static_cast<uint64_t>(num_passes);
        total_ops_ += schedule.total_ops;
        compute_energy_mj_ += static_cast<double>(schedule.total_ops) * get_pj_per_op() / 1e9;
        tiles_processed_ += static_cast<uint64_t>(num_passes);

        // Record memory accesses for stats.
        if (memory_hierarchy_ != nullptr) {
            sc_core::sc_time read_delay(pass_setup_ns, sc_core::SC_NS);
            memory_hierarchy_->record_access(schedule.unique_weight_bytes, read_delay, tlm::TLM_READ_COMMAND);
            if (schedule.total_output_bytes > 0) {
                sc_core::sc_time write_delay(mem_config_.l2_latency_cycles + schedule.total_output_bytes * l2_ns_per_byte, sc_core::SC_NS);
                memory_hierarchy_->record_access(schedule.total_output_bytes, write_delay, tlm::TLM_WRITE_COMMAND);
            }
        }
    } else {
        // ------------------------------------------------------------------
        // Tile-stationary execution model (default)
        // ------------------------------------------------------------------
        // L1 is modeled as very high BW (1 TB/s) so latency dominates.
        double l1_ns_per_byte = 1.0 / 1024.0;

        // Per-PE accumulated times — each PE executes its assigned tiles sequentially.
        std::vector<sc_core::sc_time> pe_tile_time(config_.rows * config_.cols, sc_core::SC_ZERO_TIME);
        std::vector<uint64_t> pe_compute_cycles(config_.rows * config_.cols, 0);

        sc_core::sc_time max_read_delay = sc_core::SC_ZERO_TIME;
        sc_core::sc_time max_write_delay = sc_core::SC_ZERO_TIME;
        uint64_t total_tile_read_bytes = 0;
        uint64_t total_tile_write_bytes = 0;
        uint64_t sum_tile_compute_cycles = 0;

        // Track how many PEs actually receive work for contention modeling.
        std::vector<bool> pe_active(config_.rows * config_.cols, false);

        for (const auto& tile : schedule.tiles) {
            int pe_idx = tile.pe_row * config_.cols + tile.pe_col;
            if (pe_idx < 0 || pe_idx >= static_cast<int>(pe_tile_time.size())) continue;
            pe_active[pe_idx] = true;

            // Compute time for this tile on a SINGLE PE, including control overhead.
            uint64_t raw_compute_cycles = 0;
            if (tile.ops > 0) {
                raw_compute_cycles = (tile.ops + static_cast<uint64_t>(config_.ops_per_cycle) - 1)
                                      / static_cast<uint64_t>(config_.ops_per_cycle);
            }
            // Control overhead (dispatch, sync, bookkeeping) scales with compute.
            uint64_t overhead_cycles = static_cast<uint64_t>(
                std::ceil(static_cast<double>(raw_compute_cycles) * config_.control_overhead_pct));
            uint64_t tile_compute_cycles = raw_compute_cycles + overhead_cycles;
            sc_core::sc_time compute_time(tile_compute_cycles * ns_per_cycle(), sc_core::SC_NS);

            // L1 load: read input + weights from L2 into PE scratchpad.
            sc_core::sc_time l1_load_time = sc_core::SC_ZERO_TIME;
            unsigned int l1_read_len = static_cast<unsigned int>(tile.input_bytes + tile.weight_bytes);
            if (l1_read_len > 0) {
                l1_load_time = sc_core::sc_time(mem_config_.l1_latency_cycles + l1_read_len * l1_ns_per_byte, sc_core::SC_NS);
            }

            // L2 write: write output from PE back to L2.
            sc_core::sc_time write_delay = sc_core::SC_ZERO_TIME;
            unsigned int write_len = static_cast<unsigned int>(tile.output_bytes);
            if (write_len > 0) {
                write_delay = sc_core::sc_time(mem_config_.l2_latency_cycles + write_len * l2_ns_per_byte, sc_core::SC_NS);
            }

            // Pipelined tile execution:
            //   L1 load -> compute (read from L1) -> L2 write
            // L1 load and compute can partially overlap if compute is long,
            // but for TLM simplicity we model as sequential: l1_load + max(compute, write)
            sc_core::sc_time tile_time = l1_load_time + std::max(compute_time, write_delay);
            pe_tile_time[pe_idx] += tile_time;
            pe_compute_cycles[pe_idx] += tile_compute_cycles;

            if (l1_load_time > max_read_delay) {
                max_read_delay = l1_load_time;
            }
            if (write_delay > max_write_delay) {
                max_write_delay = write_delay;
            }

            total_tile_read_bytes += l1_read_len;
            total_tile_write_bytes += write_len;
            sum_tile_compute_cycles += tile_compute_cycles;
            total_ops_ += tile.ops;
            compute_energy_mj_ += static_cast<double>(tile.ops) * get_pj_per_op() / 1e9;
            ++tiles_processed_;
        }

        // Find the slowest PE (max of accumulated tile times).
        // Because all PEs run in parallel, the layer finishes when the
        // slowest PE finishes its tile queue.
        sc_core::sc_time max_pe_time = sc_core::SC_ZERO_TIME;
        uint64_t max_pe_compute_cycles = 0;
        for (size_t i = 0; i < pe_tile_time.size(); ++i) {
            if (pe_tile_time[i] > max_pe_time) {
                max_pe_time = pe_tile_time[i];
                max_pe_compute_cycles = pe_compute_cycles[i];
            }
        }

        // total_compute_cycles tracks the compute cycles of the slowest PE
        // (elapsed compute time), so bottleneck ratios remain meaningful.
        total_compute_cycles_ = max_pe_compute_cycles;

        // Wait for the slowest PE to finish.
        sc_core::wait(max_pe_time);

        // Record parallel L2 memory accesses for stats.  Because all PEs access L2
        // simultaneously, the elapsed memory stall is the max, but the total bytes
        // moved is the sum.
        if (memory_hierarchy_ != nullptr) {
            if (max_read_delay > sc_core::SC_ZERO_TIME) {
                memory_hierarchy_->record_access(total_tile_read_bytes, max_read_delay, tlm::TLM_READ_COMMAND);
            }
            if (max_write_delay > sc_core::SC_ZERO_TIME) {
                memory_hierarchy_->record_access(total_tile_write_bytes, max_write_delay, tlm::TLM_WRITE_COMMAND);
            }
        }
    }
}

double PEArray::utilization() const {
    if (tiles_processed_ == 0) return 0.0;
    if (total_compute_cycles_ == 0) return 0.0;
    uint64_t ideal_cycles = total_ops_ / (static_cast<uint64_t>(config_.rows) * config_.cols * config_.ops_per_cycle);
    if (ideal_cycles == 0) return 1.0;
    return std::min(1.0, static_cast<double>(ideal_cycles) / static_cast<double>(total_compute_cycles_));
}

void PEArray::reset_stats() {
    total_compute_cycles_ = 0;
    total_stall_cycles_ = 0;
    total_ops_ = 0;
    tiles_processed_ = 0;
    compute_energy_mj_ = 0.0;
}

} // namespace accel_sim
