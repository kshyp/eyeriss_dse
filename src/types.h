#ifndef TYPES_H
#define TYPES_H

#include <cstdint>
#include <string>
#include <vector>

namespace accel_sim {

// Architecture configuration
struct PEArrayConfig {
    int rows = 16;
    int cols = 16;
    int freq_mhz = 1000;
    int ops_per_cycle = 16;
    std::string precision = "int8";
    double control_overhead_pct = 0.05;  // e.g. 0.05 = 5% control overhead
    std::string dataflow_type = "tile_stationary";  // tile_stationary | row_stationary | weight_stationary | output_stationary
    int pass_control_cycles = 2000;      // control overhead per row-stationary pass (~2 µs @ 1 GHz)
    double pj_per_op = 0.0;              // 0 means "derive from precision"
};

struct MemoryConfig {
    int l1_sram_kb = 64;
    int l2_sram_kb = 2048;
    int dram_bw_gbps = 64;
    int sram_bw_gbps = 256;
    int glb_broadcast_bw_gbps = 0;  // 0 means "use sram_bw_gbps"
    int l1_latency_cycles = 1;
    int l2_latency_cycles = 10;
    int dram_latency_cycles = 100;
    double pj_per_byte_dram = 100.0;
    double pj_per_byte_l2 = 10.0;
    double pj_per_byte_l1 = 1.0;
};

struct NoCConfig {
    std::string topology = "mesh";
    std::string routing = "xy";
    int flit_width = 128;
    int link_latency_cycles = 1;
    int router_delay_cycles = 2;
    double pj_per_flit_per_hop = 0.5;
};

struct WorkloadConfig {
    std::string type = "conv2d";
    int batch_size = 1;
    int input_channels = 64;
    int output_channels = 128;
    int kernel_size = 3;
    int input_height = 56;
    int input_width = 56;
    int stride = 1;
    int padding = 1;
    int groups = 1;
};

struct ArchConfig {
    PEArrayConfig pe_array;
    MemoryConfig memory;
    NoCConfig noc;
    WorkloadConfig workload;
    std::vector<WorkloadConfig> workloads;  // Multi-layer support; if empty, use 'workload'
};

// Workload tile assigned to a PE
struct Tile {
    uint64_t ops = 0;
    uint64_t input_bytes = 0;
    uint64_t weight_bytes = 0;
    uint64_t output_bytes = 0;
    int pe_row = 0;
    int pe_col = 0;
};

// Schedule for one layer
struct LayerSchedule {
    std::string layer_name;
    std::vector<Tile> tiles;
    uint64_t total_ops = 0;
    uint64_t total_input_bytes = 0;
    uint64_t total_weight_bytes = 0;
    uint64_t total_output_bytes = 0;
    // Bytes that must be loaded from DRAM into the L2/global buffer once per layer.
    // With data reuse, only these unique bytes are fetched from DRAM; PEs read
    // their individual slices from the shared L2 buffer.
    uint64_t unique_input_bytes = 0;
    uint64_t unique_weight_bytes = 0;
    // Layer shape — needed for dataflow-aware scheduling (row-stationary, etc.)
    int output_height = 0;
    int output_width = 0;
    int output_channels = 0;
    int input_channels = 0;
    int kernel_height = 0;
    int kernel_width = 0;
    int groups = 1;
};

// Simulation results
struct SimResult {
    uint64_t total_cycles = 0;
    uint64_t compute_cycles = 0;
    uint64_t memory_stall_cycles = 0;
    uint64_t noc_stall_cycles = 0;
    double pe_utilization = 0.0;
    uint64_t bytes_read = 0;
    uint64_t bytes_written = 0;
    std::string bottleneck = "compute";
    std::vector<std::pair<std::string, uint64_t>> layer_compute_cycles;
    std::vector<std::pair<std::string, double>> layer_utilization;
    // Energy tracking (new)
    double compute_energy_mj = 0.0;
    double mem_energy_mj = 0.0;
    double noc_energy_mj = 0.0;
    double total_energy_mj = 0.0;
    // Inter-layer overlap tracking (new)
    uint64_t overlapped_cycles_saved = 0;
    std::vector<std::pair<std::string, uint64_t>> layer_total_cycles;
};

} // namespace accel_sim

#endif // TYPES_H
