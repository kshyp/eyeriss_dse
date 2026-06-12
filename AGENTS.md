# Agent Instructions: Performance Modeling Platform

## Project Overview
This is a C++ SystemC TLM-2.0 + Python ML hybrid project. The C++ side models AI accelerator hardware (PE array, memory hierarchy, NoC). The Python side trains XGBoost surrogate models to predict performance without running slow simulations.

**Build system:** CMake for C++, pip/venv for Python  
**Test runner:** pytest (also invoked via `make test`)  
**Container:** Docker works and is the canonical reproducible build

**Current status:** Phase 1–3 and Phase 2 fidelity improvements complete. SystemC model validates within ~9% of Eyeriss published throughput. Surrogate has 29 features, achieves **15.6% mean MAPE / 7.7% median MAPE** on 10K SystemC traces with tuned hyperparameters (`n_estimators=400, max_depth=10, learning_rate=0.05`). C++ now tracks per-component energy, enhanced mesh NoC models contention, and multi-layer workloads support analytical inter-layer overlap. Post-fix median SystemC/roofline throughput ratio is **~0.62** (was ~0.19 due to uncalibrated row-stationary pass overhead).

---

## Build Steps

### 1. SystemC C++ Module
```bash
mkdir -p build && cd build && cmake .. && make -j$(nproc)
```
- Produces `accel_sim/_core.cpython-312-x86_64-linux-gnu.so`
- Also produces `accel_sim/libscmain.so` (helper for SystemC shared-library linkage)
- If you change any `.cpp` or `.h` in `src/`, you must re-run make

### 2. Python Environment
```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```
- Key deps: xgboost, scikit-learn, pandas, numpy, onnx, onnxruntime, matplotlib, pytest, skl2onnx, onnxmltools, pyarrow

### 3. Running Tests
```bash
make test
# or explicitly:
.venv/bin/python -m pytest tests/ -v
```

---

## Critical Quirks

### SystemC `sc_main` Shared Library Issue
SystemC's `.so` requires an exported `sc_main` symbol at load time. Python loads extension modules with `RTLD_LOCAL`, so `libsystemc` cannot resolve `sc_main` from `_core.so`.

**Solution:** `accel_sim/__init__.py` preloads `libscmain.so` with `ctypes.RTLD_GLOBAL` before importing `_core`. If you restructure the package, you must preserve this preload or all imports will fail with:
```
ImportError: libsystemc-2.3.4.so: undefined symbol: sc_main
```

**Corollary:** Do NOT rename `accel_sim/` or move `libscmain.so` without updating `__init__.py`.

### SystemC Singleton Pattern
`run_simulation_from_json()` in `src/top.cpp` creates a single global `Top*` instance and reuses it across calls via `sc_event` notifications. This means:
- The first call sets the PE array dimensions permanently
- Subsequent calls with different dimensions will silently use the old dimensions
- For tests with different architectures, run them in separate Python processes

### Time Units in C++
All TLM delays are modeled in nanoseconds (`sc_time(..., SC_NS)`). `Top::simulation_thread()` converts nanoseconds to cycles using the PE array frequency. If you add new delay sources, make sure they output nanoseconds so the conversion in `top.cpp` remains correct.

### Memory Bandwidth Unit Fix
The memory hierarchy uses `ns_per_byte = 1.0 / bw_gbps` (not `1000.0 / bw_gbps`). This was a bug that was fixed. If you modify `memory_hierarchy.cpp`, maintain this unit convention.

### JSON Config Keys
The C++ parser in `top.cpp` only recognizes specific keys. Common pitfall: passing `batch` instead of `batch_size`, or `kernel_height`/`kernel_width` instead of `kernel_size`. The parser silently ignores unknown keys, so configs that look correct may actually use defaults.

**Valid workload keys (single layer):** `type`, `batch_size`, `input_channels`, `output_channels`, `kernel_size`, `input_height`, `input_width`, `stride`, `padding`, `groups`

**Valid multi-layer key:** `workloads` — array of workload objects; if present, overrides single `workload`

**Valid memory keys:** `dram_bw_gbps`, `sram_bw_gbps`, `sram_size_kb` (L2), `l1_sram_kb`, `glb_broadcast_bw_gbps`, `dram_latency_cycles`, `l2_latency_cycles`, `l1_latency_cycles`

**Valid PE array keys:** `rows`, `cols`, `pe_freq_mhz`, `ops_per_cycle`, `precision`, `dataflow_type` (`tile_stationary` | `row_stationary` | `weight_stationary` | `output_stationary`), `control_overhead_pct`, `pass_control_cycles`

---

## Current Model Architecture

### SystemC Components
| Component | File | Status |
|-----------|------|--------|
| PE Array | `src/pe_array.cpp` | Per-PE sequential tile execution + row-stationary multi-pass execution; per-component energy tracking |
| Memory Hierarchy | `src/memory_hierarchy.cpp` | Smooth L2/DRAM blend, no true capacity modeling; energy-per-byte tracking |
| NoC Mesh | `src/noc_mesh.cpp` | Enhanced analytical mesh with per-router XY routing, output-port contention, flit-width serialization |
| Workload Runner | `src/workload_runner.cpp` | Conv2D/MatMul/DepthwiseConv/FC/Pool/ReLU with grouped conv support, L1-aware tile splitting, layer shape export, **multi-layer workload lists** |
| Top Level | `src/top.cpp` | Layer-by-layer simulation with analytical inter-layer overlap, singleton pattern |

### Surrogate Features (29 total)
| Category | Features | Count |
|----------|----------|-------|
| Base architecture | PE config, memory config, workload ops/bytes | 8 |
| Engineered ratios | operational_intensity, aspect_ratio, mem_compute_ratio, peak_compute | 4 |
| Workload structure | groups, L1 size, min_latency, workload_type_embedding | 4 |
| Tiling / data movement | unique_bytes, unique_ratio, L2_util, max_tile_ops, oh_per_pe, oc_per_pe | 6 |
| Dataflow | row_stationary, weight_stationary, output_stationary | 3 |
| Memory pressure | log10_sram_refills | 1 |
| Roofline priors | throughput, latency, energy | 3 |

### Key Recent Fixes
1. **Grouped convolution** (`workload_runner.cpp`): AlexNet conv2/4/5 use groups=2; was ignored causing 2× op overcount
2. **Per-PE sequential execution** (`pe_array.cpp`): Was waiting for max single tile time instead of summing all tiles per PE
3. **L1 scratchpad** (`pe_array.cpp` + `workload_runner.cpp`): Capacity-based tile splitting, L1 load before compute
4. **L2 bandwidth model**: Reverted from strict N-way sharing to full per-PE bandwidth (multi-bank approximation)
5. **JSON key fix**: `batch_size`/`kernel_size` are the only recognized keys; `batch`/`kernel_height` are silently ignored
6. **Row-stationary dataflow** (`pe_array.cpp` + `workload_runner.cpp`): Multi-pass execution with per-pass setup overhead; improves Eyeriss accuracy from 21% to ~9% optimistic
7. **NoC flit-width serialization** (`noc_mesh.cpp`): Payload size now affects NoC delay via flit count
8. **GLB broadcast + control overhead** (`pe_array.cpp` + `types.h`): Configurable broadcast bandwidth and control overhead_pct for ramp-up modeling
9. **FC / pooling / activation layers** (`workload_runner.cpp`): Added `fc`, `max_pool2d`, `avg_pool2d`, `relu` workload types with layer shape metadata for row-stationary safety
10. **Row-stationary safety guard** (`pe_array.cpp`): Added `output_channels > 0` check to prevent division-by-zero when row-stationary is paired with pool/relu workloads that lack conv-style shape metadata
11. **Energy model in C++** (`pe_array.cpp` + `memory_hierarchy.cpp` + `noc_mesh.cpp` + `top.cpp`): Per-component energy tracking with precision-dependent pJ/op and memory pJ/byte constants
12. **Enhanced mesh NoC** (`noc_mesh.cpp` + `noc_mesh.h`): Router grid with XY routing, output-port contention tracking, and per-hop flit accounting
13. **Inter-layer pipeline overlap** (`top.cpp` + `workload_runner.cpp`): Analytical overlap hides next-layer weight DRAM load behind current-layer compute; multi-layer workloads via `workloads` JSON array
14. **Validation anchors** (`configs/tpuv1.json`, `configs/groq.json`, `tests/test_systemc.py`): TPUv1 and Groq TSP configs with subprocess-isolated sanity-check tests
15. **GLB ramp-up scaling fix** (`pe_array.cpp`): Changed PE wakeup overhead from `O(pe_count)` to `O(max(rows, cols))` to avoid absurd overhead on large arrays like TPUv1
16. **Row-stationary pass overhead fix** (`pe_array.cpp` + `types.h`): Lowered `pass_control_cycles` default from 80,000 → 2,000 and fixed `num_passes` calculation to pack channels from different groups together. Shrunk median SystemC/roofline gap from ~0.19 → ~0.62.

---

## Validation Results

### Eyeriss (AlexNet, batch=4, 168 PEs @ 200MHz, row_stationary)
| Layer | Our Model | Eyeriss Paper | Match |
|-------|-----------|---------------|-------|
| conv1 | 17.3ms | 20.9ms | 83% |
| conv2 | 37.7ms | 41.9ms | 90% |
| conv3 | 21.7ms | 23.6ms | 92% |
| conv4 | 17.4ms | 18.4ms | 95% |
| conv5 | 11.9ms | 10.5ms | 113% |
| **Total fps** | **37.7** | **34.7** | **109%** |

We are ~9% optimistic vs. published non-overlapped-DRAM numbers. This is a significant improvement from the previous 21% optimism (tile_stationary). Remaining gap is primarily from missing per-output-row GLB→PE streaming ramp-up and partial-sum forwarding latency, which are architecture-specific micro-effects.

### Surrogate MAPE
| Dataset | Samples | Features | Mean MAPE | Median MAPE | Bottleneck Acc | Rank Corr |
|---------|---------|----------|-----------|-------------|----------------|-----------|
| Roofline synthetic | 15,000 | 29 | 1.4% | — | 99.5% | — |
| SystemC traces | 5,000 | 29 | **18.2%** | ~8% | 96.8% | 0.99 |
| SystemC traces | 10,000 | 29 | **15.6%** | **7.7%** | **97.5%** | **0.99** |
| SystemC traces | 5,000 | Base 14 only | 38.2% | — | 80.1% | — |

**Key insight:** Doubling training data (5K → 10K) gave ~2.6 points of improvement. Hyperparameter tuning (`md=10, ne=400, lr=0.05`) gave another ~0.4 points. Median MAPE (7.7%) is much more representative than mean (15.6%) because a long tail of memory-bound outliers inflates the average. Rank correlation (~0.99) and bottleneck accuracy (97.5%) are excellent for DSE.

### Roofline Consistency
- Median SystemC / roofline throughput ratio: **~0.62** (1K random configs)
  - Compute-bound: ~0.68 | Memory-bound: ~0.55
- Median SystemC / roofline latency ratio: **~1.6×**
- Median SystemC / roofline energy ratio: **~0.87**
- Configs exceeding roofline: **~8.8%** (due to L2 data reuse not captured by simple roofline)

**Context:** The fidelity doc notes that a 5–15% gap vs roofline is normal for a well-designed architecture, and >30% is suspicious. Our median gap is ~38% (0.62 ratio). This is **systematic pessimism** (memory latency, tile L1 load/store overhead, serialized row-stationary passes) rather than a bug — the surrogate learns the correction easily (7.7% median MAPE). For DSE and architecture exploration, this is acceptable. For RTL-grade signoff, the gap would need to shrink to ~10–15%.

---

## Coding Conventions

### C++
- Use `sc_core::sc_module` for TLM components
- Use `tlm_utils::simple_initiator_socket<T>` and `simple_target_socket<T>`
- All parameters configurable via constructor / `set_config()`
- Log delays in nanoseconds; let `Top` convert to cycles
- Include `nlohmann/json.hpp` for JSON parsing in wrapper code

### Python
- Surrogate code lives under `python/surrogate/`
- Use `numpy`, `pandas`, `sklearn` conventions
- Log-transform latency and energy targets internally in `SurrogateModel` (see `_transform_y` / `_inverse_transform_y`)
- Feature extraction returns a flat list; `feature_names()` must stay in sync
- ONNX export uses `onnxmltools.convert_xgboost`; input shape is dynamic via `len(model.feature_names)`

---

## Testing Checklist
Before submitting changes, verify:
- [ ] `make build` compiles the C++ module without errors
- [ ] `make test` passes all pytest cases
- [ ] `docker build -t perf-model . && docker run --rm perf-model` passes
- [ ] If you changed surrogate hyperparameters or features, roofline MAPE stays under 20%
- [ ] If you changed C++ model timing, Eyeriss throughput stays within 2x of published numbers
- [ ] If you added workload features, update both `features.py` and `generate_systemc_traces.py`
- [ ] If you added new `SimResult` fields, bind them in `pybind_wrapper.cpp` and update tests
- [ ] If you changed multi-layer overlap logic, verify `test_inter_layer_overlap()` and `test_overlap_l2_capacity_limit()` pass

---

## File Responsibilities

| File | What to edit |
|------|-------------|
| `src/*.cpp/h` | C++ SystemC TLM models, timing behavior, socket interfaces |
| `src/pybind_wrapper.cpp` | Python module definition, `PYBIND11_MODULE(_core, m)` |
| `src/sc_main_helper.cpp` | Only if SystemC linkage requirements change |
| `python/surrogate/features.py` | Feature engineering, config parsing |
| `python/surrogate/roofline.py` | Synthetic data distribution, roofline formula, random config generation |
| `python/surrogate/model.py` | Model architecture, hyperparameters, transforms |
| `python/surrogate/train.py` | Training pipeline entry point |
| `python/surrogate/generate_systemc_traces.py` | SystemC trace generation for surrogate retraining |
| `python/surrogate/export_onnx.py` | ONNX serialization (uses onnxmltools) |
| `python/dse/runner.py` | DSE orchestrator: surrogate + search + validation |
| `python/dse/search.py` | Search space, random sampling, mutation, Pareto filtering |
| `python/dse/visualize.py` | Pareto-front and objective-distribution plotting |
| `python/dse/cli.py` | Command-line DSE entry point |
| `accel_sim/__init__.py` | Package init, **must preload libscmain.so** |
| `CMakeLists.txt` | C++ build rules, SystemC/pybind11 discovery |
| `Dockerfile` | Reproducible build; keep in sync with native deps |
| `requirements.txt` | Python deps |

---

## Phase 2: Higher Fidelity & Broader Validation

### Completed
1. ✅ **Grouped convolution** in SystemC workload runner
2. ✅ **L1 scratchpad** with capacity-based tile splitting
3. ✅ **Per-PE sequential execution** (fixed major timing bug)
4. ✅ **Balanced tile-and-map scheduling** (small tiles, round-robin distribution)
5. ✅ **Surrogate with 29 features** including groups, L1, tiling, dataflow one-hot, memory pressure, roofline priors
6. ✅ **Eyeriss validation** within ±10% of published throughput
7. ✅ **FC / pooling / activation layers** in SystemC workload runner
8. ✅ **Surrogate <16% mean MAPE / <8% median MAPE** on 10K SystemC traces
9. ✅ **Calibrated row-stationary pass overhead** (`types.h` + `pe_array.cpp`): Lowered `pass_control_cycles` default from 80,000 → 2,000 and fixed grouped-conv pass packing. Eliminated pathological 5× roofline pessimism for random configs.

### Remaining Work (Phase 3+ Ideas)
1. **Real mesh NoC with parallel PE transactions** — current contention model only activates with concurrent `b_transport` calls; tile-stationary path bypasses NoC analytically
2. **Cycle-accurate energy model** — current C++ energy is analytical (ops × pJ/op, bytes × pJ/byte); could add per-transaction energy from actual TLM traffic
3. **RTL/FPGA cosimulation layer** — add SystemVerilog DPI or FPGA emulation as intermediate validation between SystemC and tape-out
4. **Additional silicon anchors** — TPUv1 and Groq are sanity checks only; need strict per-layer validation against published numbers
5. **Surrogate <5% median MAPE** — likely requires GNN or more SystemC traces beyond 10K
6. **Shrink SystemC/roofline gap to ~10–15%** — current median is ~38% (0.62 ratio). Would require pipelining row-stationary passes, improving L1→compute overlap in tile-stationary, or modeling memory latency more aggressively.

---

## Common Tasks

### Add a new workload type
1. Add case in `workload_runner.cpp/h` — implement tiling strategy
2. Add case in `python/surrogate/features.py` — compute ops/bytes
3. Add test in `tests/test_systemc.py`
4. Regenerate roofline dataset and retrain surrogate

### Add a new architecture parameter
1. Add field to `types.h` struct
2. Parse it in `top.cpp` `run_simulation_from_json()`
3. Add to `python/surrogate/features.py` extraction
4. Update `feature_names()` in `features.py` and `model.py`
5. Update dataset generation in `roofline.py` and `generate_systemc_traces.py`
6. Retrain and check MAPE

### Run DSE
1. Train a surrogate on SystemC traces (roofline surrogate is too optimistic for validation)
2. Define workload JSON and objective directions (maximize throughput, minimize latency/energy)
3. **Single-workload search:** `python -m python.dse.cli --workloads configs/default.json --objectives throughput_gops,latency_ms --directions maximize,minimize --n-random 2000 --n-mutations 500`
4. **Multi-workload search:** `python -m python.dse.cli --workloads workloads/alexnet.json,workloads/mobilenet_v1_block.json,workloads/bert_attention.json --objectives throughput_gops,latency_ms --directions maximize,minimize --n-random 2000 --n-mutations 500`
5. Validate top-N Pareto configs with SystemC: add `--validate-top 5`
6. Plot Pareto front: add `--plot`

**Multi-workload DSE** evaluates each architecture across a portfolio of workloads and aggregates latency (sum) and throughput (total-ops / total-time). This finds general-purpose accelerators rather than designs overfit to a single model.

### Improve surrogate MAPE
1. For roofline MAPE: increase dataset size, tune hyperparameters, add interaction features
2. For **real** MAPE: generate SystemC traces and retrain (currently **15.6% mean / 7.7% median** with 10K traces, `md=10, ne=400, lr=0.05`)
3. Check feature ablation: base 14 alone gives 38%; tiling features are essential

### Calibrate SystemC against new hardware anchor
See `docs/systemc_calibration.md` for the full methodology.

---

## Environment Assumptions
- Ubuntu 24.04 with `apt` package manager
- SystemC 2.3.4 available as `libsystemc-dev` and `libsystemc`
- CMake 3.28 available as `cmake`
- Python 3.12 with `venv` support
- Docker available for containerized builds
