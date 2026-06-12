#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "top.h"
#include "types.h"
#include <dlfcn.h>

namespace py = pybind11;
using namespace accel_sim;

PYBIND11_MODULE(_core, m) {
    m.doc() = "Accelerator performance simulator using SystemC TLM-2.0";
    
    // Promote our symbols to global scope so libsystemc can find sc_main
    Dl_info info;
    if (dladdr((void*)&run_simulation_from_json, &info) && info.dli_fname) {
        dlopen(info.dli_fname, RTLD_NOLOAD | RTLD_GLOBAL);
    }
    
    m.def("run_simulation", &run_simulation_from_json,
          "Run SystemC simulation for given config JSON string",
          py::arg("config_json"));
    
    py::class_<SimResult>(m, "SimResult")
        .def_readonly("total_cycles", &SimResult::total_cycles)
        .def_readonly("compute_cycles", &SimResult::compute_cycles)
        .def_readonly("memory_stall_cycles", &SimResult::memory_stall_cycles)
        .def_readonly("noc_stall_cycles", &SimResult::noc_stall_cycles)
        .def_readonly("pe_utilization", &SimResult::pe_utilization)
        .def_readonly("bytes_read", &SimResult::bytes_read)
        .def_readonly("bytes_written", &SimResult::bytes_written)
        .def_readonly("bottleneck", &SimResult::bottleneck)
        .def_readonly("compute_energy_mj", &SimResult::compute_energy_mj)
        .def_readonly("mem_energy_mj", &SimResult::mem_energy_mj)
        .def_readonly("noc_energy_mj", &SimResult::noc_energy_mj)
        .def_readonly("total_energy_mj", &SimResult::total_energy_mj)
        .def_readonly("overlapped_cycles_saved", &SimResult::overlapped_cycles_saved)
        .def_property_readonly("layer_breakdown", [](const SimResult& r) {
            py::list breakdown;
            for (size_t i = 0; i < r.layer_compute_cycles.size(); ++i) {
                py::dict item;
                item["layer"] = r.layer_compute_cycles[i].first;
                item["cycles"] = r.layer_compute_cycles[i].second;
                if (i < r.layer_utilization.size()) {
                    item["utilization"] = r.layer_utilization[i].second;
                } else {
                    item["utilization"] = 0.0;
                }
                if (i < r.layer_total_cycles.size()) {
                    item["total_cycles"] = r.layer_total_cycles[i].second;
                } else {
                    item["total_cycles"] = 0;
                }
                breakdown.append(item);
            }
            return breakdown;
        })
        ;
}
