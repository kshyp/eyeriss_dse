#include "top.h"
#include <nlohmann/json.hpp>
#include <cmath>

namespace accel_sim {

Top::Top(sc_core::sc_module_name name, const ArchConfig& config)
    : sc_core::sc_module(name), config_(config) {
    pe_array_ = std::make_unique<PEArray>("pe_array", config.pe_array);
    memory_ = std::make_unique<MemoryHierarchy>("memory", config.memory);
    noc_ = std::make_unique<NoCMesh>("noc", config.noc, config.pe_array.rows, config.pe_array.cols);
    workload_ = std::make_unique<WorkloadRunner>(config);
    
    pe_array_->socket.bind(noc_->target_socket);
    noc_->initiator_socket.bind(memory_->target_socket);
    pe_array_->set_memory_hierarchy(memory_.get());
    
    SC_THREAD(simulation_thread);
}

void Top::start(const ArchConfig& config) {
    config_ = config;
    pe_array_->set_config(config.pe_array);
    pe_array_->set_memory_config(config.memory);
    memory_->set_config(config.memory);
    noc_->set_config(config.noc);
    workload_ = std::make_unique<WorkloadRunner>(config);
    start_event_.notify();
}

void Top::simulation_thread() {
    while (true) {
        wait(start_event_);
        
        auto schedules = workload_->generate_schedule();
        
        pe_array_->reset_stats();
        memory_->reset_stats();
        noc_->reset_stats();
        
        result_ = SimResult();
        double ns_per_cycle = 1000.0 / config_.pe_array.freq_mhz;
        auto ns_to_cycles = [ns_per_cycle](uint64_t ns) -> uint64_t {
            return static_cast<uint64_t>(std::llround(static_cast<double>(ns) / ns_per_cycle));
        };
        sc_core::sc_time start_time = sc_core::sc_time_stamp();
        
        std::vector<uint64_t> layer_total_ns;
        
        for (const auto& sched : schedules) {
            sc_core::sc_time layer_start = sc_core::sc_time_stamp();
            uint64_t layer_compute_before = pe_array_->total_compute_cycles();
            
            pe_array_->process_schedule(sched);
            
            sc_core::sc_time layer_end = sc_core::sc_time_stamp();
            uint64_t layer_ns = static_cast<uint64_t>((layer_end - layer_start).to_seconds() * 1e9);
            layer_total_ns.push_back(layer_ns);
            
            uint64_t layer_compute_cycles = pe_array_->total_compute_cycles() - layer_compute_before;
            double layer_util = 0.0;
            if (sched.total_ops > 0) {
                uint64_t peak_ops_per_cycle = static_cast<uint64_t>(config_.pe_array.rows) * config_.pe_array.cols * config_.pe_array.ops_per_cycle;
                uint64_t ideal_cycles = (sched.total_ops + peak_ops_per_cycle - 1) / peak_ops_per_cycle;
                if (ideal_cycles > 0 && layer_compute_cycles > 0) {
                    layer_util = std::min(1.0, static_cast<double>(ideal_cycles) / static_cast<double>(layer_compute_cycles));
                }
            }
            
            result_.layer_compute_cycles.emplace_back(sched.layer_name, layer_compute_cycles);
            result_.layer_utilization.emplace_back(sched.layer_name, layer_util);
            result_.layer_total_cycles.emplace_back(sched.layer_name, ns_to_cycles(layer_ns));
        }
        
        sc_core::sc_time end_time = sc_core::sc_time_stamp();
        sc_core::sc_time elapsed = end_time - start_time;
        double total_ns = elapsed.to_seconds() * 1e9;
        
        // Analytical inter-layer overlap: hide layer_{i+1} weight DRAM load behind layer_i compute.
        double overlap_ns = 0.0;
        for (size_t i = 0; i + 1 < schedules.size(); ++i) {
            // Estimate weight load time for next layer
            double next_weight_load_ns = 0.0;
            if (schedules[i+1].unique_weight_bytes > 0 && config_.memory.dram_bw_gbps > 0) {
                double blend = std::min(1.0, static_cast<double>(schedules[i+1].unique_weight_bytes) / 1024.0);
                double ns_per_byte_dram = 1.0 / std::max(static_cast<double>(config_.memory.dram_bw_gbps), 1.0);
                double ns_per_byte_l2 = 1.0 / std::max(static_cast<double>(config_.memory.sram_bw_gbps), 1.0);
                double ns_per_byte = (1.0 - blend) * ns_per_byte_l2 + blend * ns_per_byte_dram;
                double latency = (1.0 - blend) * config_.memory.l2_latency_cycles + blend * config_.memory.dram_latency_cycles;
                next_weight_load_ns = latency + static_cast<double>(schedules[i+1].unique_weight_bytes) * ns_per_byte;
            }
            
            // Capacity check: can next layer weights fit alongside current layer outputs in L2?
            uint64_t total_needed = schedules[i].total_output_bytes + schedules[i+1].unique_weight_bytes;
            if (total_needed <= static_cast<uint64_t>(config_.memory.l2_sram_kb) * 1024) {
                // Overlap is bounded by the current layer's compute time.
                // Approximate compute time as total layer time minus a small overhead.
                double compute_ns = static_cast<double>(layer_total_ns[i]) * 0.85;
                overlap_ns += std::min(compute_ns, next_weight_load_ns);
            }
        }
        
        uint64_t overlap_cycles = ns_to_cycles(static_cast<uint64_t>(overlap_ns));
        result_.overlapped_cycles_saved = overlap_cycles;
        
        // Convert ns-based stats to cycles at PE array frequency
        
        result_.total_cycles = ns_to_cycles(static_cast<uint64_t>(total_ns));
        if (result_.total_cycles > overlap_cycles) {
            result_.total_cycles -= overlap_cycles;
        }
        result_.compute_cycles = pe_array_->total_compute_cycles();
        result_.memory_stall_cycles = ns_to_cycles(memory_->memory_stall_cycles());
        result_.noc_stall_cycles = ns_to_cycles(noc_->noc_stall_cycles());
        result_.pe_utilization = pe_array_->utilization();
        result_.bytes_read = memory_->bytes_read();
        result_.bytes_written = memory_->bytes_written();
        
        // Aggregate energy from all components
        result_.compute_energy_mj = pe_array_->compute_energy_mj();
        result_.mem_energy_mj = memory_->mem_energy_mj();
        result_.noc_energy_mj = noc_->noc_energy_mj();
        result_.total_energy_mj = result_.compute_energy_mj + result_.mem_energy_mj + result_.noc_energy_mj;
        
        double total_cycles_d = static_cast<double>(result_.total_cycles);
        double compute_fraction = total_cycles_d > 0 ? result_.compute_cycles / total_cycles_d : 0.0;
        double mem_fraction = total_cycles_d > 0 ? result_.memory_stall_cycles / total_cycles_d : 0.0;
        double noc_fraction = total_cycles_d > 0 ? result_.noc_stall_cycles / total_cycles_d : 0.0;
        
        if (mem_fraction >= compute_fraction && mem_fraction >= noc_fraction) {
            result_.bottleneck = "memory";
        } else if (noc_fraction >= compute_fraction && noc_fraction >= mem_fraction) {
            result_.bottleneck = "noc";
        } else {
            result_.bottleneck = "compute";
        }
    }
}

// --- Python wrapper helpers ---

static Top* g_top = nullptr;
static bool g_initialized = false;

SimResult run_simulation_from_json(const std::string& json_str) {
    using json = nlohmann::json;
    json j = json::parse(json_str);
    
    ArchConfig config;
    
    if (j.contains("pe_array")) {
        auto& pe = j["pe_array"];
        if (pe.contains("rows")) config.pe_array.rows = pe["rows"];
        if (pe.contains("cols")) config.pe_array.cols = pe["cols"];
        if (pe.contains("pe_freq_mhz")) config.pe_array.freq_mhz = pe["pe_freq_mhz"];
        if (pe.contains("ops_per_cycle")) config.pe_array.ops_per_cycle = pe["ops_per_cycle"];
        if (pe.contains("precision")) config.pe_array.precision = pe["precision"];
        if (pe.contains("control_overhead_pct")) config.pe_array.control_overhead_pct = pe["control_overhead_pct"];
        if (pe.contains("dataflow_type")) config.pe_array.dataflow_type = pe["dataflow_type"];
        if (pe.contains("pass_control_cycles")) config.pe_array.pass_control_cycles = pe["pass_control_cycles"];
    }
    
    if (j.contains("memory")) {
        auto& mem = j["memory"];
        if (mem.contains("l1_sram_kb")) config.memory.l1_sram_kb = mem["l1_sram_kb"];
        if (mem.contains("l2_sram_kb")) config.memory.l2_sram_kb = mem["l2_sram_kb"];
        if (mem.contains("dram_bw_gbps")) config.memory.dram_bw_gbps = mem["dram_bw_gbps"];
        if (mem.contains("sram_bw_gbps")) config.memory.sram_bw_gbps = mem["sram_bw_gbps"];
        if (mem.contains("glb_broadcast_bw_gbps")) config.memory.glb_broadcast_bw_gbps = mem["glb_broadcast_bw_gbps"];
    }
    
    if (j.contains("noc")) {
        auto& noc = j["noc"];
        if (noc.contains("topology")) config.noc.topology = noc["topology"];
        if (noc.contains("routing")) config.noc.routing = noc["routing"];
        if (noc.contains("flit_width")) config.noc.flit_width = noc["flit_width"];
    }
    
    if (j.contains("workloads")) {
        for (const auto& wl : j["workloads"]) {
            WorkloadConfig wlc;
            if (wl.contains("type")) wlc.type = wl["type"];
            if (wl.contains("batch_size")) wlc.batch_size = wl["batch_size"];
            if (wl.contains("input_channels")) wlc.input_channels = wl["input_channels"];
            if (wl.contains("output_channels")) wlc.output_channels = wl["output_channels"];
            if (wl.contains("kernel_size")) wlc.kernel_size = wl["kernel_size"];
            if (wl.contains("input_height")) wlc.input_height = wl["input_height"];
            if (wl.contains("input_width")) wlc.input_width = wl["input_width"];
            if (wl.contains("stride")) wlc.stride = wl["stride"];
            if (wl.contains("padding")) wlc.padding = wl["padding"];
            if (wl.contains("groups")) wlc.groups = wl["groups"];
            config.workloads.push_back(wlc);
        }
    }
    
    if (j.contains("workload")) {
        auto& wl = j["workload"];
        if (wl.contains("type")) config.workload.type = wl["type"];
        if (wl.contains("batch_size")) config.workload.batch_size = wl["batch_size"];
        if (wl.contains("input_channels")) config.workload.input_channels = wl["input_channels"];
        if (wl.contains("output_channels")) config.workload.output_channels = wl["output_channels"];
        if (wl.contains("kernel_size")) config.workload.kernel_size = wl["kernel_size"];
        if (wl.contains("input_height")) config.workload.input_height = wl["input_height"];
        if (wl.contains("input_width")) config.workload.input_width = wl["input_width"];
        if (wl.contains("stride")) config.workload.stride = wl["stride"];
        if (wl.contains("padding")) config.workload.padding = wl["padding"];
        if (wl.contains("groups")) config.workload.groups = wl["groups"];
    }
    
    if (!g_initialized) {
        g_top = new Top("top", config);
        sc_core::sc_start();
        g_initialized = true;
    }
    
    g_top->start(config);
    sc_core::sc_start();
    
    return g_top->get_result();
}

} // namespace accel_sim

// Dummy sc_main required by SystemC shared library linkage
extern "C" int sc_main(int argc, char* argv[]) {
    (void)argc;
    (void)argv;
    return 0;
}
