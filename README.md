# Performance Modeling Platform

A multi-fidelity performance modeling framework for AI accelerator architecture exploration.

Combines **SystemC TLM-2.0 simulation**, **XGBoost surrogate models**, and **area-constrained multi-objective DSE** to systematically explore accelerator design spaces. Validated against published Eyeriss silicon data.

> **Status:** Research prototype / portfolio project. Not a commercial product.

---

## Why This Exists

High-fidelity performance modeling is the bottleneck in accelerator design. Cycle-accurate simulators and commercial ESL tools (e.g., Synopsys Platform Architect) are accurate but too slow for systematic design-space exploration. Architects end up simulating a handful of configs and picking the least-worst one.

This project demonstrates an alternative workflow:

1. **Roofline analytical model** — instant upper bound, useful for feature engineering
2. **SystemC TLM-2.0 simulator** — cycle-approximate ground truth
3. **XGBoost surrogate** — trained on SystemC traces, predicts metrics in microseconds
4. **Area-constrained DSE** — searches thousands of configs and returns Pareto-optimal architectures
5. **SystemC validation** — run the top-N candidates through the real simulator

![Methodology](linkedin_methodology.png)

---

## Key Results

### Surrogate Accuracy (vs. SystemC ground truth)

| Metric | Value |
|--------|-------|
| Mean MAPE | **11.0%** |
| Median MAPE | **~7.7%** |
| Bottleneck accuracy | **94.6%** |
| Rank correlation | **~0.99** |
| Training data | 15,000 SystemC traces |
| Training time | ~16 seconds on CPU |

### SystemC Validation (Eyeriss AlexNet, batch=4, 168 PEs @ 200 MHz)

| Layer | This Model | Eyeriss Paper | Match |
|-------|-----------|---------------|-------|
| conv1 | 17.3 ms | 20.9 ms | 83% |
| conv2 | 37.7 ms | 41.9 ms | 90% |
| conv3 | 21.7 ms | 23.6 ms | 92% |
| conv4 | 17.4 ms | 18.4 ms | 95% |
| conv5 | 11.9 ms | 10.5 ms | 113% |
| **Throughput fps** | **37.7** | **34.7** | **109%** |

Overall: **~9% optimistic** vs. published non-overlapped-DRAM numbers.

### Area-Constrained DSE Finding

For a standard Conv2D workload (64→128 channels, 56×56), the default hand-tuned config is:

```
16×16 PEs @ 1000 MHz, tile-stationary, int8, ops/cycle=16, L2=2048 KB
```

The DSE found a config at **the same die area** that dominates it on all three objectives:

```
16×32 PEs @ 2000 MHz, row-stationary, int8, ops/cycle=8, L2=1024 KB
```

| Metric | Default | Optimized | Improvement |
|--------|---------|-----------|-------------|
| Latency | 0.173 ms | **0.087 ms** | **2.0× faster** |
| Energy | 0.369 mJ | **0.088 mJ** | **4.2× lower** |
| Throughput | 2,834 GOP/s | **5,873 GOP/s** | **2.1× higher** |
| Area | 1.00× | **0.92×** | **8% smaller** |

The optimization is not "throw more silicon at it" — it's a better use of the same area via row-stationary dataflow and tighter memory sizing.

![Pareto Front](linkedin_pareto.png)

---

## Quick Start

### Prerequisites

- Ubuntu 24.04 (or Docker)
- CMake 3.28+, g++
- SystemC 2.3.4, pybind11, nlohmann/json
- Python 3.12

### Native Build

```bash
# Install system dependencies
sudo apt-get install -y cmake libsystemc-dev libsystemc \
    nlohmann-json3-dev python3-pybind11 pybind11-dev build-essential

# Create Python virtual environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Build SystemC module
make build

# Run tests
make test
```

### Docker Build

```bash
docker build -t perf-model .
docker run --rm perf-model
```

---

## Usage

### Run a SystemC Simulation

```python
import accel_sim
import json

with open("configs/default.json") as f:
    config = f.read()

result = accel_sim.run_simulation(config)
print(f"Total cycles: {result.total_cycles}")
print(f"Bottleneck: {result.bottleneck}")
print(f"Energy: {result.total_energy_mj} mJ")
```

### Train the Surrogate on SystemC Traces

```python
from python.surrogate.train import train_surrogate

result = train_surrogate(
    dataset="models_fresh_15k/systemc_traces_15k.parquet",
    output_dir="models",
)
print(result["metrics"])
# {'mape_throughput_gops': 12.27,
#  'mape_latency_ms': 10.84,
#  'mape_energy_mj': 9.89,
#  'bottleneck_accuracy': 94.6,
#  'mean_mape': 11.0}
```

### Run Area-Constrained DSE

```python
from python.dse.runner import DSE
from python.dse.search import estimate_area
import json

dse = DSE(surrogate_path="models_fresh_15k")

with open("configs/default.json") as f:
    default_cfg = json.load(f)

del default_cfg["workload"]
default_area = estimate_area(default_cfg)

workload = {
    "type": "conv2d", "batch_size": 1,
    "input_channels": 64, "output_channels": 128,
    "kernel_size": 3, "input_height": 56, "input_width": 56,
}

result = dse.search(
    base_workload=workload,
    objectives=[
        {"metric": "throughput_gops", "direction": "maximize"},
        {"metric": "latency_ms", "direction": "minimize"},
        {"metric": "energy_mj", "direction": "minimize"},
    ],
    constraints={"area": lambda s: s <= default_area},
    n_random=500,
    n_mutations=200,
    seed=42,
)

print(f"Pareto-optimal configs: {len(result.pareto_front)}")
```

### CLI Entry Point

```bash
python -m python.dse.cli \
  --workload configs/default.json \
  --objectives throughput_gops,latency_ms \
  --directions maximize,minimize \
  --n-random 2000 --n-mutations 500 \
  --validate-top 5 --plot
```

---

## Project Structure

```
├── accel_sim/              # Python package (auto-preloads sc_main helper)
│   ├── __init__.py
│   ├── _core*.so           # pybind11 extension
│   └── libscmain.so        # SystemC sc_main helper
├── src/                    # C++ SystemC TLM sources
│   ├── pe_array.cpp/h      # PE grid compute model
│   ├── memory_hierarchy.cpp/h
│   ├── noc_mesh.cpp/h      # Mesh NoC with XY routing
│   ├── workload_runner.cpp/h
│   ├── top.cpp/h
│   ├── pybind_wrapper.cpp
│   └── sc_main_helper.cpp
├── python/
│   ├── surrogate/          # Surrogate training & inference
│   │   ├── features.py
│   │   ├── model.py
│   │   ├── train.py
│   │   ├── roofline.py
│   │   └── export_onnx.py
│   └── dse/                # Design-space exploration
│       ├── runner.py
│       ├── search.py
│       ├── visualize.py
│       └── cli.py
├── configs/                # Example accelerator configs
│   ├── default.json
│   ├── eyeriss.json
│   ├── tpuv1.json
│   └── groq.json
├── workloads/              # Example workload portfolios
│   ├── alexnet.json
│   ├── mobilenet_v1_block.json
│   └── bert_attention.json
├── models_fresh_15k/       # Pre-generated 15K SystemC traces
│   └── systemc_traces_15k.parquet
├── tests/                  # pytest suite (26 tests)
├── CMakeLists.txt
├── Dockerfile
├── Makefile
└── requirements.txt
```

---

## Model Architecture

### SystemC Components

| Component | Model | Status |
|-----------|-------|--------|
| PE Array | Tile-stationary + row-stationary dataflows, per-component energy | ✅ |
| Memory Hierarchy | L1/L2/DRAM with bandwidth + latency annotations | ✅ |
| NoC | Mesh with XY routing, output-port contention, flit serialization | ✅ |
| Workload Runner | Conv2D, MatMul, DepthwiseConv, FC, pooling, ReLU | ✅ |
| Energy Model | pJ/op + pJ/byte analytical energy tracking | ✅ |
| Multi-layer Overlap | Analytical inter-layer pipeline overlap | ✅ |

### Surrogate Features (29 total)

- Base architecture (PE config, memory config, workload ops/bytes)
- Engineered ratios (operational intensity, aspect ratio, memory/compute ratio)
- Workload structure (groups, L1 size, min latency, workload type)
- Tiling / data-movement features (unique bytes, L2 utilization, tile ops)
- Dataflow one-hot encoding
- Memory pressure (log10 SRAM refills)
- Roofline priors (throughput, latency, energy)

---

## Validation & Known Limitations

### What's Validated

- SystemC model vs. Eyeriss published throughput: **~9% error**
- Surrogate vs. SystemC: **11% mean MAPE**, **0.99 rank correlation**
- Full pytest suite: **26 tests passing**

### What's Not Perfect

| Limitation | Impact |
|------------|--------|
| TLM abstraction | No cycle-accurate arbitration, flit-level NoC, or per-cycle PE state machines |
| Energy model | Analytical (ops × pJ/op + bytes × pJ/byte), not from actual switching activity |
| Area model | Relative proxy, not physical mm² or post-synthesis gate count |
| Search heuristic | Random + mutation; Bayesian optimization is future work |
| Ground truth | Only Eyeriss has strict per-layer validation; TPUv1/Groq are sanity checks only |

---

## Roadmap

- [ ] Bayesian optimization with BoTorch/GPyTorch
- [ ] Multi-fidelity active learning (roofline → surrogate → SystemC)
- [ ] Graph neural network surrogate for variable-size architectures
- [ ] Cycle-accurate energy model from TLM traffic
- [ ] RTL/FPGA cosimulation layer

---

## References

- Chen et al., "Eyeriss: A Spatial Architecture for Energy-Efficient Dataflow for Convolutional Neural Networks," ISCA 2016
- Williams, Waterman, Patterson, "Roofline: An Insightful Visual Performance Model for Multicore Architectures," CACM 2009
- SystemC: https://www.accellera.org/downloads/standards/systemc
- PyBind11: https://pybind11.readthedocs.io/
- XGBoost: https://xgboost.readthedocs.io/

---

## License

MIT License — see [LICENSE](LICENSE).
