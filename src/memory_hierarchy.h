#ifndef MEMORY_HIERARCHY_H
#define MEMORY_HIERARCHY_H

#include <systemc>
#include <tlm.h>
#include <tlm_utils/simple_target_socket.h>
#include "types.h"

namespace accel_sim {

class MemoryHierarchy : public sc_core::sc_module {
public:
    tlm_utils::simple_target_socket<MemoryHierarchy> target_socket;
    
    SC_HAS_PROCESS(MemoryHierarchy);
    MemoryHierarchy(sc_core::sc_module_name name, const MemoryConfig& config);
    
    void b_transport(tlm::tlm_generic_payload& trans, sc_core::sc_time& delay);
    
    // Record a memory access for stat tracking without performing a TLM transaction.
    // Useful when memory time is computed analytically (e.g., parallel PE accesses).
    void record_access(uint64_t bytes, const sc_core::sc_time& delay, tlm::tlm_command cmd);
    
    uint64_t bytes_read() const { return bytes_read_; }
    uint64_t bytes_written() const { return bytes_written_; }
    uint64_t memory_stall_cycles() const { return memory_stall_cycles_; }
    double mem_energy_mj() const { return mem_energy_mj_; }
    void reset_stats();
    void set_config(const MemoryConfig& config) { config_ = config; }
    
private:
    MemoryConfig config_;
    uint64_t bytes_read_ = 0;
    uint64_t bytes_written_ = 0;
    uint64_t memory_stall_cycles_ = 0;
    double mem_energy_mj_ = 0.0;
};

} // namespace accel_sim

#endif // MEMORY_HIERARCHY_H
