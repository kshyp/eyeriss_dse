#ifndef TOP_H
#define TOP_H

#include <systemc>
#include "types.h"
#include "pe_array.h"
#include "memory_hierarchy.h"
#include "noc_mesh.h"
#include "workload_runner.h"
#include <memory>

namespace accel_sim {

class Top : public sc_core::sc_module {
public:
    SC_HAS_PROCESS(Top);
    Top(sc_core::sc_module_name name, const ArchConfig& config);
    
    void start(const ArchConfig& config);
    SimResult get_result() const { return result_; }
    
private:
    ArchConfig config_;
    std::unique_ptr<PEArray> pe_array_;
    std::unique_ptr<MemoryHierarchy> memory_;
    std::unique_ptr<NoCMesh> noc_;
    std::unique_ptr<WorkloadRunner> workload_;
    sc_core::sc_event start_event_;
    SimResult result_;
    
    void simulation_thread();
};

// Free function exposed to Python
SimResult run_simulation_from_json(const std::string& json_str);

} // namespace accel_sim

#endif // TOP_H
