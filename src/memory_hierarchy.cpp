#include "memory_hierarchy.h"
#include <cstring>
#include <cmath>

namespace accel_sim {

MemoryHierarchy::MemoryHierarchy(sc_core::sc_module_name name, const MemoryConfig& config)
    : sc_core::sc_module(name), target_socket("target_socket"), config_(config) {
    target_socket.register_b_transport(this, &MemoryHierarchy::b_transport);
}

void MemoryHierarchy::b_transport(tlm::tlm_generic_payload& trans, sc_core::sc_time& delay) {
    tlm::tlm_command cmd = trans.get_command();
    unsigned int len = trans.get_data_length();
    
    // Streaming memory model — no unrealistic capacity cliff.
    //
    // In our two-phase architecture, Phase A loads unique tensors from off-chip
    // DRAM into the on-chip L2.  This is a cold fetch, so the transfer is
    // bandwidth-bound by DRAM regardless of whether the data fits in L2.
    // The "fits in L2" property only affects Phase B (data reuse), not the
    // speed of the initial load.
    //
    // To avoid the previous step-function artefact (511KB = L2 speed,
    // 512KB = DRAM speed), we use a smooth blend:
    //   - Tiny transfers (< 1KB) are latency-dominated (L2-like).
    //   - Large transfers are bandwidth-dominated (DRAM-like).
    //   - The transition is continuous over the first 1KB.
    double ns_per_byte_l2  = 1.0 / std::max(static_cast<double>(config_.sram_bw_gbps), 1.0);
    double ns_per_byte_dram = 1.0 / std::max(static_cast<double>(config_.dram_bw_gbps), 1.0);
    
    double blend = std::min(1.0, static_cast<double>(len) / 1024.0);
    double ns_per_byte = (1.0 - blend) * ns_per_byte_l2 + blend * ns_per_byte_dram;
    double latency     = (1.0 - blend) * config_.l2_latency_cycles + blend * config_.dram_latency_cycles;
    
    sc_core::sc_time access_delay(latency + len * ns_per_byte, sc_core::SC_NS);
    
    delay += access_delay;
    
    // Track stats in nanoseconds
    memory_stall_cycles_ += static_cast<uint64_t>(access_delay.to_seconds() * 1e9);
    
    // Energy: blend of DRAM and L2 energy per byte
    double dram_energy = static_cast<double>(len) * blend * config_.pj_per_byte_dram / 1e9;
    double l2_energy = static_cast<double>(len) * (1.0 - blend) * config_.pj_per_byte_l2 / 1e9;
    mem_energy_mj_ += dram_energy + l2_energy;
    
    if (cmd == tlm::TLM_READ_COMMAND) {
        bytes_read_ += len;
        unsigned char* data_ptr = trans.get_data_ptr();
        if (data_ptr) {
            std::memset(data_ptr, 0, len);
        }
    } else if (cmd == tlm::TLM_WRITE_COMMAND) {
        bytes_written_ += len;
    }
    
    trans.set_response_status(tlm::TLM_OK_RESPONSE);
}

void MemoryHierarchy::record_access(uint64_t bytes, const sc_core::sc_time& delay, tlm::tlm_command cmd) {
    memory_stall_cycles_ += static_cast<uint64_t>(delay.to_seconds() * 1e9);
    // Analytical accesses via record_access are treated as L2 (not DRAM)
    mem_energy_mj_ += static_cast<double>(bytes) * config_.pj_per_byte_l2 / 1e9;
    if (cmd == tlm::TLM_READ_COMMAND) {
        bytes_read_ += bytes;
    } else if (cmd == tlm::TLM_WRITE_COMMAND) {
        bytes_written_ += bytes;
    }
}

void MemoryHierarchy::reset_stats() {
    bytes_read_ = 0;
    bytes_written_ = 0;
    memory_stall_cycles_ = 0;
    mem_energy_mj_ = 0.0;
}

} // namespace accel_sim
