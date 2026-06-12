#ifndef PE_ARRAY_H
#define PE_ARRAY_H

#include <systemc>
#include <tlm.h>
#include <tlm_utils/simple_initiator_socket.h>
#include "types.h"
#include "memory_hierarchy.h"
#include <functional>

namespace accel_sim {

class PEArray : public sc_core::sc_module {
public:
    tlm_utils::simple_initiator_socket<PEArray> socket;
    
    SC_HAS_PROCESS(PEArray);
    PEArray(sc_core::sc_module_name name, const PEArrayConfig& config);
    
    // Process a single tile; blocks for compute + memory time
    void process_tile(const Tile& tile);
    
    // Bulk process an entire layer schedule with parallel PEs and pipelining.
    void process_schedule(const LayerSchedule& schedule);
    
    uint64_t total_compute_cycles() const { return total_compute_cycles_; }
    uint64_t total_stall_cycles() const { return total_stall_cycles_; }
    uint64_t total_ops() const { return total_ops_; }
    double utilization() const;
    double compute_energy_mj() const { return compute_energy_mj_; }
    void reset_stats();
    
    void set_config(const PEArrayConfig& config) { config_ = config; }
    void set_memory_config(const MemoryConfig& config) { mem_config_ = config; }
    void set_memory_hierarchy(MemoryHierarchy* mem) { memory_hierarchy_ = mem; }
    
private:
    PEArrayConfig config_;
    MemoryConfig mem_config_;
    MemoryHierarchy* memory_hierarchy_ = nullptr;
    uint64_t total_compute_cycles_ = 0;
    uint64_t total_stall_cycles_ = 0;
    uint64_t total_ops_ = 0;
    uint64_t tiles_processed_ = 0;
    double compute_energy_mj_ = 0.0;
    
    double ns_per_cycle() const { return 1000.0 / config_.freq_mhz; }
    double get_pj_per_op() const;
    
    // Helpers for pipelined parallel execution.
    sc_core::sc_time compute_tile_compute_time(const Tile& tile) const;
    sc_core::sc_time do_b_transport_read(uint64_t bytes);
    sc_core::sc_time do_b_transport_write(uint64_t bytes);
};

} // namespace accel_sim

#endif // PE_ARRAY_H
