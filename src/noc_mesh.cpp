#include "noc_mesh.h"
#include <cmath>
#include <algorithm>

namespace accel_sim {

NoCMesh::NoCMesh(sc_core::sc_module_name name, const NoCConfig& config, int rows, int cols)
    : sc_core::sc_module(name), target_socket("target_socket"), initiator_socket("initiator_socket"),
      config_(config), rows_(rows), cols_(cols) {
    target_socket.register_b_transport(this, &NoCMesh::b_transport);
    // Initialise router grid for enhanced analytical mesh
    routers_.resize(rows_, std::vector<RouterState>(cols_));
}

void NoCMesh::b_transport(tlm::tlm_generic_payload& trans, sc_core::sc_time& delay) {
    uint64_t addr = trans.get_address();
    int src_row = static_cast<int>((addr >> 48) & 0xFFFF);
    int src_col = static_cast<int>((addr >> 32) & 0xFFFF);
    int dst_row = static_cast<int>((addr >> 16) & 0xFFFF);
    int dst_col = static_cast<int>(addr & 0xFFFF);
    
    // Clamp to mesh bounds; out-of-bounds falls back to average hop estimate
    if (src_row >= rows_) src_row = rows_ - 1;
    if (src_col >= cols_) src_col = cols_ - 1;
    if (dst_row >= rows_) dst_row = rows_ - 1;
    if (dst_col >= cols_) dst_col = cols_ - 1;
    if (src_row < 0) src_row = 0;
    if (src_col < 0) src_col = 0;
    if (dst_row < 0) dst_row = 0;
    if (dst_col < 0) dst_col = 0;
    
    double link_ns = static_cast<double>(config_.link_latency_cycles);
    double router_ns = static_cast<double>(config_.router_delay_cycles);
    
    // Flit-width serialization: flit_width is in bits; data_length is in bytes.
    double flit_width_bits = static_cast<double>(config_.flit_width);
    if (flit_width_bits <= 0) flit_width_bits = 128.0;
    unsigned int len = trans.get_data_length();
    double num_flits = std::ceil(static_cast<double>(len) * 8.0 / flit_width_bits);
    
    int hops = hop_count(src_row, src_col, dst_row, dst_col);
    
    // Compute enhanced mesh delay with per-router contention
    sc_core::sc_time mesh_delay = compute_mesh_delay(
        src_row, src_col, dst_row, dst_col, num_flits, link_ns, router_ns);
    
    delay += mesh_delay;
    noc_stall_cycles_ += static_cast<uint64_t>(mesh_delay.to_seconds() * 1e9);
    
    // NoC energy: num_flits * hops * pj_per_flit_per_hop
    if (hops > 0) {
        noc_energy_mj_ += num_flits * static_cast<double>(hops) * config_.pj_per_flit_per_hop / 1e9;
    }
    
    noc_flits_routed_ += static_cast<uint64_t>(num_flits * static_cast<double>(hops));
    
    initiator_socket->b_transport(trans, delay);
}

int NoCMesh::hop_count(int src_row, int src_col, int dst_row, int dst_col) const {
    return std::abs(dst_row - src_row) + std::abs(dst_col - src_col);
}

int NoCMesh::direction_for_hop(int current_row, int current_col, int next_row, int next_col) const {
    if (next_row < current_row) return 0; // North
    if (next_row > current_row) return 1; // South
    if (next_col > current_col) return 2; // East
    if (next_col < current_col) return 3; // West
    return 0;
}

sc_core::sc_time NoCMesh::compute_mesh_delay(
    int src_row, int src_col, int dst_row, int dst_col,
    double num_flits, double link_ns, double router_ns) {
    
    if (src_row == dst_row && src_col == dst_col) {
        return sc_core::SC_ZERO_TIME;
    }
    
    // Current simulation time in nanoseconds (for contention modelling)
    double arrival_ns = sc_core::sc_time_stamp().to_seconds() * 1e9;
    
    // Walk the XY route hop-by-hop, accumulating delay and contention
    double accumulated_ns = 0.0;
    double total_contention_ns = 0.0;
    
    int r = src_row;
    int c = src_col;
    
    while (r != dst_row || c != dst_col) {
        int next_r = r;
        int next_c = c;
        
        // XY routing: X first, then Y
        if (c != dst_col) {
            next_c += (dst_col > c) ? 1 : -1;
        } else if (r != dst_row) {
            next_r += (dst_row > r) ? 1 : -1;
        }
        
        int port = direction_for_hop(r, c, next_r, next_c);
        
        // Bounds check for router grid (paranoia)
        if (r >= 0 && r < rows_ && c >= 0 && c < cols_) {
            RouterState& router = routers_[r][c];
            
            double arrival_at_router = arrival_ns + accumulated_ns;
            double port_free = router.last_finish_time_ns[port];
            
            // Contention: wait if port is still busy
            double contention = std::max(0.0, port_free - arrival_at_router);
            total_contention_ns += contention;
            
            // Update port occupancy: head flit + trailing flits pipelined
            // The port is occupied for router pipeline + all flits * link latency
            double occupancy = router_ns + num_flits * link_ns;
            router.last_finish_time_ns[port] = arrival_at_router + contention + occupancy;
            
            router.flits_routed += static_cast<uint64_t>(num_flits);
            router.contention_delay_ns += contention;
        }
        
        // Advance accumulated delay for this hop
        accumulated_ns += link_ns + router_ns;
        
        r = next_r;
        c = next_c;
    }
    
    // Total delay = hop delays + serialization of trailing flits + contention
    double total_ns = accumulated_ns + (num_flits * link_ns) + total_contention_ns;
    
    noc_contention_delay_ns_ += total_contention_ns;
    
    return sc_core::sc_time(total_ns, sc_core::SC_NS);
}

void NoCMesh::reset_stats() {
    noc_stall_cycles_ = 0;
    noc_energy_mj_ = 0.0;
    noc_flits_routed_ = 0;
    noc_contention_delay_ns_ = 0.0;
    
    // Reset router port occupancy times to 0 (ports are free at start of new run)
    for (int r = 0; r < rows_; ++r) {
        for (int c = 0; c < cols_; ++c) {
            for (int i = 0; i < 4; ++i) {
                routers_[r][c].last_finish_time_ns[i] = 0.0;
            }
            routers_[r][c].flits_routed = 0;
            routers_[r][c].contention_delay_ns = 0.0;
        }
    }
}

} // namespace accel_sim
