# Performance Modeling Platform: Design Document
## For Coding Agent Implementation

**Version:** 1.0  
**Date:** 2026-05-24  
**Author:** Sujatha Kashyap  
**Status:** Ready for Implementation

---

## 1. EXECUTIVE SUMMARY

Build a cloud-based performance modeling platform that lets inference chip startups evaluate architectures without hiring a $250K System Architect. The platform combines SystemC TLM simulation, neural surrogate models, and Bayesian Design Space Exploration (DSE) to predict performance in hours instead of weeks.

**Target customer:** Series A/B inference chip startups (Groq, Tenstorrent, MemryX, Majestic Labs, etc.)  
**Value prop:** Replace 6-month tool-building + $250K hire with $60K/year SaaS subscription  
**Key metric:** Surrogate MAPE < 15% vs SystemC ground truth

---

## 2. SYSTEM ARCHITECTURE

### 2.1 High-Level Data Flow

```
Architecture Config (JSON) -> SystemC TLM Simulator -> Trace (cycles, BW)
                                                          |
                                                          v
                                              Neural Surrogate (XGBoost/GNN)
                                                          |
                                                          v
                                              DSE Engine (Bayesian Opt)
                                                          |
                                                          v
                                              Validation (SystemC check)
                                                          |
                                                          v
                                              Results Report (Pareto, charts)
```

### 2.2 Component Breakdown

| Component | Technology | Purpose |
|-----------|-----------|---------|
| SystemC Simulator | C++ TLM-2.0 + pybind11 | Ground-truth cycle-accurate simulation |
| Trace Store | Parquet + GCS | Versioned trace storage |
| Surrogate Trainer | PyTorch/XGBoost + ONNX | Fast performance prediction |
| DSE Engine | BoTorch + GPyTorch | Multi-objective optimization |
| Web API | FastAPI + PostgreSQL + Redis | Customer interface + job queue |
| Job Orchestration | Celery + spot instances | Async simulation/training jobs |

---

## 3. DELIVERABLE A: SystemC PE Array Model Scaffold

### 3.1 Scope

Build a **configurable, parameterized SystemC TLM model** of a generic AI accelerator PE array. This is the "hello world" that proves the simulation -> trace -> surrogate loop works.

### 3.2 Architecture Parameters (Configurable via JSON)

```json
{
  "pe_array": {
    "rows": 16,
    "cols": 16,
    "pe_freq_mhz": 1000,
    "ops_per_cycle": 16,
    "precision": "int8"
  },
  "memory": {
    "l1_sram_kb": 64,
    "l2_sram_kb": 2048,
    "dram_bw_gbps": 64,
    "sram_bw_gbps": 256
  },
  "noc": {
    "topology": "mesh",
    "routing": "xy",
    "flit_width": 128
  },
  "workload": {
    "type": "conv2d",
    "batch_size": 1,
    "input_channels": 64,
    "output_channels": 128,
    "kernel_size": 3,
    "input_height": 56,
    "input_width": 56
  }
}
```

### 3.3 Model Components to Implement

#### 3.3.1 PE Array (pe_array.cpp / pe_array.h)
- **Responsibility:** Model a grid of Processing Elements
- **Parameters:** rows, cols, freq, ops/cycle, precision
- **Behavior:** 
  - Each PE receives activations + weights, computes MACs
  - Track compute cycles, stall cycles (waiting for data)
  - Output: total_compute_cycles, pe_utilization
- **TLM Interface:** tlm::tlm_target_socket for config, tlm::tlm_initiator_socket for memory requests

#### 3.3.2 Memory Hierarchy (memory_hierarchy.cpp / memory_hierarchy.h)
- **Responsibility:** Model L1 (per-PE), L2 (shared), DRAM
- **Parameters:** L1_size, L2_size, L2_bw, DRAM_bw, latency_cycles
- **Behavior:**
  - L1: single-cycle access, limited capacity
  - L2: multi-cycle access, larger capacity
  - DRAM: high latency, high bandwidth
  - Track: memory_stall_cycles, bytes_read, bytes_written
- **TLM Interface:** tlm::tlm_target_socket for PE requests

#### 3.3.3 NoC (noc_mesh.cpp / noc_mesh.h)
- **Responsibility:** Model mesh Network-on-Chip
- **Parameters:** rows, cols, routing_algorithm, flit_width, link_latency
- **Behavior:**
  - XY routing (simplest)
  - Track: packet_injection_time, packet_delivery_time, network_congestion
  - Model: link contention, router delay
- **TLM Interface:** tlm::tlm_initiator_socket + tlm::tlm_target_socket per router

#### 3.3.4 Workload Runner (workload_runner.cpp / workload_runner.h)
- **Responsibility:** Map a DNN layer onto the PE array
- **Supported workloads:** Conv2D, MatMul, DepthwiseConv
- **Behavior:**
  - Tiling: split input/weights across PEs
  - Scheduling: determine which PE does which tile
  - Track: total_ops, data_movement_bytes, compute_efficiency
- **Input:** JSON workload spec
- **Output:** Schedule + expected performance

#### 3.3.5 Top-Level + PyBind Wrapper (top.cpp / pybind_wrapper.cpp)
- **Responsibility:** Instantiate all components, run simulation, expose to Python
- **PyBind11 API:**
  ```cpp
  PYBIND11_MODULE(accel_sim, m) {
      m.def("run_simulation", &run_simulation, 
            "Run SystemC simulation for given config",
            py::arg("config_json"));
  }
  ```
- **Return value:** Python dict with:
  ```python
  {
      "total_cycles": int,
      "compute_cycles": int,
      "memory_stall_cycles": int,
      "noc_stall_cycles": int,
      "pe_utilization": float,
      "bytes_read": int,
      "bytes_written": int,
      "bottleneck": str,  # "compute" | "memory" | "noc"
      "layer_breakdown": [
          {"layer": "conv1", "cycles": 1234, "utilization": 0.85},
          ...
      ]
  }
  ```

### 3.4 Build Requirements

- **SystemC 2.3.4** (open source, Accellera)
- **TLM-2.0** (included with SystemC)
- **pybind11** (header-only, pip installable)
- **CMake** build system
- **Docker** container for reproducible builds

### 3.5 Validation Target

Validate against **Eyeriss** (published numbers):
- PE array: 168 PEs (12x14)
- Clock: 200 MHz
- Workload: AlexNet / VGG-16
- Published: 33.6 frames/sec @ 278 mW
- Your model should predict: within 20% of published throughput

---

## 4. DELIVERABLE B: Surrogate Model Architecture Design

### 4.1 Problem Statement

Given an architecture configuration (7-15 parameters), predict performance metrics (throughput, latency, energy) in <1ms instead of running minutes-long SystemC simulation.

### 4.2 Input Features (Architecture Encoding)

| Feature | Type | Range | Encoding |
|---------|------|-------|----------|
| pe_count | int | 64-4096 | log2(pe_count) |
| pe_freq_ghz | float | 0.5-2.0 | raw |
| ops_per_cycle | int | 8-128 | log2 |
| sram_size_kb | int | 512-8192 | log2 |
| sram_bw_gbps | int | 128-1024 | log2 |
| dram_bw_gbps | int | 32-256 | log2 |
| workload_ops | float | 1e8-1e12 | log10 |
| workload_bytes | float | 1e6-1e9 | log10 |
| operational_intensity | float | 1-1000 | computed (ops/bytes) |
| pe_array_aspect_ratio | float | 0.5-2.0 | rows/cols |
| memory_compute_ratio | float | 0.1-10.0 | sram_bw / compute_peak |

**Total features:** 11 (expandable as we add architecture families)

### 4.3 Target Outputs

| Output | Type | Range | Unit |
|--------|------|-------|------|
| throughput_gops | float | 1-10000 | GOP/s |
| latency_ms | float | 0.1-1000 | milliseconds |
| energy_mj | float | 0.1-100 | millijoules |
| bottleneck | categorical | compute/memory/noc | - |

### 4.4 Model Candidates

#### 4.4.1 Baseline: XGBoost (Start Here)
- **Why:** Fast training (minutes), interpretable, handles tabular data well
- **Architecture:** 100 estimators, max_depth=6, learning_rate=0.1
- **Training time:** 5 minutes on CPU for 1000 samples
- **Inference time:** <1ms on CPU
- **Expected MAPE:** 10-15% for simple architectures
- **When to use:** Phase 1, proof of concept, fast iteration

#### 4.4.2 Advanced: Graph Neural Network (Phase 2)
- **Why:** Captures topology (NoC routing, memory hierarchy structure)
- **Architecture:** 
  - Input: Architecture as graph (PEs = nodes, NoC links = edges)
  - GNN layers: 3 layers of GraphConv (PyTorch Geometric)
  - Readout: Global mean pooling + MLP
  - Output: Regression head for throughput, latency, energy
- **Training time:** 2-4 hours on T4 GPU for 5000 samples
- **Inference time:** 5-10ms on CPU (after ONNX export)
- **Expected MAPE:** 5-10% for complex architectures
- **When to use:** Phase 2, when XGBoost plateaus

#### 4.4.3 Hybrid: XGBoost + GNN Ensemble (Phase 3)
- **Why:** Combines speed of XGBoost with accuracy of GNN
- **Architecture:** 
  - XGBoost for fast first-order prediction
  - GNN for topology-aware correction
  - Ensemble: weighted average (learned weights)
- **Expected MAPE:** 3-8%
- **When to use:** Phase 3, production-grade accuracy

### 4.5 Training Pipeline

```python
def train_surrogate(trace_dataset, model_type='xgboost'):
    # 1. Load data
    df = pd.read_parquet(trace_dataset)

    # 2. Feature engineering
    X = extract_features(df['config'])
    y = df[['throughput_gops', 'latency_ms', 'energy_mj']]

    # 3. Train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    # 4. Train model
    if model_type == 'xgboost':
        model = XGBRegressor(n_estimators=100, max_depth=6)
    elif model_type == 'gnn':
        model = GNNSurrogate(num_layers=3, hidden_dim=128)

    model.fit(X_train, y_train)

    # 5. Evaluate
    y_pred = model.predict(X_test)
    mape = mean_absolute_percentage_error(y_test, y_pred)

    # 6. Export to ONNX
    onnx_path = export_to_onnx(model, 'surrogate.onnx')

    return model, mape, onnx_path
```

### 4.6 Validation Protocol

1. **Holdout test:** 20% of data, never seen during training
2. **Cross-architecture test:** Train on MemryX, test on Majestic (hard test)
3. **Out-of-distribution detection:** Flag configs where surrogate is uncertain
4. **Active learning:** Retrain on configs where error > threshold
5. **SystemC validation:** Run top-10 DSE results through SystemC to confirm

### 4.7 Success Metrics

| Phase | Model | Target MAPE | Training Data |
|-------|-------|-------------|---------------|
| 1 | XGBoost | < 20% | 1000 roofline samples |
| 2 | XGBoost | < 15% | 1000 SystemC samples |
| 3 | GNN | < 10% | 5000 SystemC samples |
| 4 | Ensemble | < 8% | 10000 SystemC samples |

---

## 5. IMPLEMENTATION PRIORITY

### Week 1-2: SystemC Scaffold (Deliverable A)
- [ ] PE array model (configurable rows/cols)
- [ ] Memory hierarchy (L1/L2/DRAM)
- [ ] NoC mesh (XY routing)
- [ ] Workload runner (Conv2D tiling)
- [ ] PyBind11 wrapper
- [ ] Docker build
- [ ] Validation against Eyeriss

### Week 3-4: Surrogate Baseline (Deliverable B)
- [ ] Feature extraction pipeline
- [ ] XGBoost training script
- [ ] ONNX export
- [ ] MAPE evaluation
- [ ] Roofline baseline comparison

### Week 5-6: Integration
- [ ] SystemC -> Trace -> Parquet pipeline
- [ ] Surrogate training on SystemC traces
- [ ] First end-to-end test
- [ ] MAPE validation

---

## 6. CODING AGENT INSTRUCTIONS

### For Deliverable A (SystemC):
1. Start with pe_array.cpp -- simplest component, most important
2. Use TLM-2.0 tlm_simple_initiator_socket / tlm_simple_target_socket
3. Make ALL parameters configurable via constructor (JSON parsed in wrapper)
4. Add sc_trace for signal tracing (we need these for validation)
5. Build incrementally: PE array -> Memory -> NoC -> Workload -> Top
6. Validate EACH component before moving to next

### For Deliverable B (Surrogate):
1. Start with XGBoost -- do not touch GNN until XGBoost works
2. Use log-transform for all count/bandwidth features
3. Add operational_intensity as engineered feature (critical!)
4. Track MAPE on holdout set from day 1
5. Export to ONNX immediately (we need fast inference for DSE)
6. Use Weights & Biases for experiment tracking (free for solo)

---

## 7. ACCEPTANCE CRITERIA

### Deliverable A (SystemC):
- [ ] Compiles with CMake + Docker
- [ ] Runs with: python -c "import accel_sim; result = accel_sim.run_simulation(config)"
- [ ] Returns dict with all required fields
- [ ] Validates within 20% of Eyeriss published throughput
- [ ] Simulation time < 5 minutes for 168-PE array

### Deliverable B (Surrogate):
- [ ] Trains in < 10 minutes on CPU (XGBoost)
- [ ] MAPE < 25% on roofline data (Phase 1 target)
- [ ] ONNX export works
- [ ] Inference time < 1ms per config
- [ ] Feature importance plot shows operational_intensity as top feature

---

## 8. RISKS & MITIGATIONS

| Risk | Likelihood | Mitigation |
|------|-----------|------------|
| SystemC compilation issues | Medium | Docker container with all deps pinned |
| XGBoost MAPE > 25% | Low | Add more engineered features, try log transforms |
| Eyeriss validation fails | Medium | Check units (ops vs MACs), check memory model |
| PyBind11 wrapper bugs | Medium | Start with simple function, add complexity gradually |
| Simulation too slow | Low | Use TLM (transaction-level), not cycle-accurate |

---

## 9. REFERENCES

- SystemC: https://www.accellera.org/downloads/standards/systemc
- TLM-2.0: Included in SystemC distribution
- PyBind11: https://pybind11.readthedocs.io/
- XGBoost: https://xgboost.readthedocs.io/
- Eyeriss paper: Chen et al., "Eyeriss: A Spatial Architecture for Energy-Efficient Dataflow for Convolutional Neural Networks", ISCA 2016
- Roofline model: Williams et al., "Roofline: An Insightful Visual Performance Model for Multicore Architectures", CACM 2009

---

END OF DESIGN DOCUMENT

Ready for coding agent implementation.
