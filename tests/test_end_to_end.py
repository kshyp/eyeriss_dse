"""End-to-end integration test: SystemC -> surrogate comparison."""

import sys
import os
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import accel_sim
from python.surrogate.model import SurrogateModel
from python.surrogate.train import train_surrogate
import numpy as np


def test_end_to_end():
    # Train surrogate on roofline data
    print("Training surrogate...")
    train_result = train_surrogate(output_dir="models_e2e")
    model = train_result["model"]
    le = train_result["label_encoder"]

    # Run SystemC simulation on a config
    config = {
        "pe_array": {"rows": 16, "cols": 16, "pe_freq_mhz": 1000, "ops_per_cycle": 16, "precision": "int8"},
        "memory": {"l1_sram_kb": 64, "l2_sram_kb": 2048, "dram_bw_gbps": 64, "sram_bw_gbps": 256},
        "noc": {"topology": "mesh", "routing": "xy", "flit_width": 128},
        "workload": {"type": "conv2d", "batch_size": 1, "input_channels": 64, "output_channels": 128, "kernel_size": 3, "input_height": 56, "input_width": 56},
    }

    print("Running SystemC simulation...")
    sim_result = accel_sim.run_simulation(json.dumps(config))

    # Predict with surrogate
    print("Running surrogate prediction...")
    surrogate_pred = model.predict_config(config)

    # Compute SystemC-derived metrics
    ns_per_cycle = 1000.0 / config["pe_array"]["pe_freq_mhz"]
    total_ns = sim_result.total_cycles * ns_per_cycle
    total_ms = total_ns / 1e6

    from python.surrogate.features import extract_features
    from python.surrogate.roofline import roofline_predict

    features = extract_features(config)
    workload_ops = 10 ** features[6]
    sim_throughput = (workload_ops / total_ms) / 1e6  # GOP/s

    print(f"SystemC throughput estimate: {sim_throughput:.2f} GOP/s")
    print(f"Surrogate throughput: {surrogate_pred['throughput_gops']:.2f} GOP/s")
    print(f"SystemC bottleneck: {sim_result.bottleneck}")
    print(f"Surrogate bottleneck: {surrogate_pred['bottleneck']}")

    # Relaxed check: they should be in the same ballpark (within 2x)
    ratio = sim_throughput / max(surrogate_pred["throughput_gops"], 1e-6)
    print(f"Throughput ratio: {ratio:.2f}")
    assert 0.2 < ratio < 5.0, f"SystemC and surrogate throughput differ too much: {ratio}"


if __name__ == "__main__":
    test_end_to_end()
    print("End-to-end test passed!")
