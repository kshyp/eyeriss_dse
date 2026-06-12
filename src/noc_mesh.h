#ifndef NOC_MESH_H
#define NOC_MESH_H

#include <systemc>
#include <tlm.h>
#include <tlm_utils/simple_target_socket.h>
#include <tlm_utils/simple_initiator_socket.h>
#include "types.h"
#include <vector>
#include <array>

namespace accel_sim {

// Lightweight router state for enhanced analytical mesh NoC.
// Tracks output-port occupancy to model contention without full flit-level simulation.
struct RouterState {
    // last_finish_time_ns for each output port: N=0, S=1, E=2, W=3
    std::array<double, 4> last_finish_time_ns = {0.0, 0.0, 0.0, 0.0};
    uint64_t flits_routed = 0;
    double contention_delay_ns = 0.0;
};

class NoCMesh : public sc_core::sc_module {
public:
    tlm_utils::simple_target_socket<NoCMesh> target_socket;
    tlm_utils::simple_initiator_socket<NoCMesh> initiator_socket;
    
    SC_HAS_PROCESS(NoCMesh);
    NoCMesh(sc_core::sc_module_name name, const NoCConfig& config, int rows, int cols);
    
    void b_transport(tlm::tlm_generic_payload& trans, sc_core::sc_time& delay);
    
    uint64_t noc_stall_cycles() const { return noc_stall_cycles_; }
    double noc_energy_mj() const { return noc_energy_mj_; }
    uint64_t noc_flits_routed() const { return noc_flits_routed_; }
    double noc_contention_delay_ns() const { return noc_contention_delay_ns_; }
    void reset_stats();
    void set_config(const NoCConfig& config) { config_ = config; }
    
private:
    NoCConfig config_;
    int rows_;
    int cols_;
    uint64_t noc_stall_cycles_ = 0;
    double noc_energy_mj_ = 0.0;
    uint64_t noc_flits_routed_ = 0;
    double noc_contention_delay_ns_ = 0.0;
    
    // 2D grid of router states for contention modeling
    std::vector<std::vector<RouterState>> routers_;
    
    int hop_count(int src_row, int src_col, int dst_row, int dst_col) const;
    
    // Direction indices: 0=N, 1=S, 2=E, 3=W
    int direction_for_hop(int current_row, int current_col, int next_row, int next_col) const;
    
    // Compute enhanced NoC delay with per-router contention
    sc_core::sc_time compute_mesh_delay(
        int src_row, int src_col, int dst_row, int dst_col,
        double num_flits, double link_ns, double router_ns);
};

} // namespace accel_sim

#endif // NOC_MESH_H
