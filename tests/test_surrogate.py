"""Tests for XGBoost surrogate model."""

import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from python.surrogate.roofline import generate_dataset
from python.surrogate.model import SurrogateModel
from python.surrogate.train import train_surrogate
import numpy as np


def test_feature_extraction():
    from python.surrogate.features import extract_features, feature_names

    config = {
        "pe_array": {"rows": 16, "cols": 16, "pe_freq_mhz": 1000, "ops_per_cycle": 16, "precision": "int8"},
        "memory": {"l1_sram_kb": 64, "l2_sram_kb": 2048, "dram_bw_gbps": 64, "sram_bw_gbps": 256},
        "noc": {"topology": "mesh", "routing": "xy", "flit_width": 128},
        "workload": {"type": "conv2d", "batch_size": 1, "input_channels": 64, "output_channels": 128, "kernel_size": 3, "input_height": 56, "input_width": 56},
    }
    features = extract_features(config)
    assert len(features) == len(feature_names()) == 27
    assert features[8] > 0  # operational_intensity


def test_roofline_dataset():
    df = generate_dataset(n_samples=100, seed=42)
    assert len(df) == 100
    assert "throughput_gops" in df.columns
    assert "latency_ms" in df.columns
    assert "energy_mj" in df.columns
    assert "bottleneck" in df.columns


def test_training():
    result = train_surrogate(output_dir="models_test")
    metrics = result["metrics"]
    print("Surrogate metrics:", metrics)
    assert metrics["mean_mape"] < 25.0, f"Mean MAPE too high: {metrics['mean_mape']}"
    assert metrics["bottleneck_accuracy"] > 50.0

    # Check feature importance
    importances = result["model"].feature_importances()
    top_feature = max(importances, key=importances.get)
    print("Top feature:", top_feature, importances[top_feature])
    # log10_roofline_throughput or operational_intensity should be among top features
    assert importances["log10_roofline_throughput"] > 0.05 or importances["operational_intensity"] > 0.05, "top feature should be important"


def test_onnx_export():
    from python.surrogate.export_onnx import export_onnx
    result = train_surrogate(output_dir="models_test_onnx")
    paths = export_onnx(result["model"], output_dir="models_test_onnx")
    assert len(paths["regressors"]) == 3
    assert os.path.exists(paths["classifier"])

    # Test inference speed
    import onnxruntime as ort

    sess = ort.InferenceSession(paths["regressors"][0])
    X = np.random.randn(1, 30).astype(np.float32)
    start = time.time()
    for _ in range(1000):
        sess.run(None, {"float_input": X})
    elapsed = (time.time() - start) / 1000.0
    print(f"ONNX inference time: {elapsed*1000:.3f} ms")
    assert elapsed < 0.001, f"ONNX inference too slow: {elapsed*1000:.3f} ms"


def test_systemc_trace_training():
    """Generate small SystemC trace dataset and train surrogate on it."""
    from python.surrogate.generate_systemc_traces import generate_systemc_traces
    from python.surrogate.train import train_surrogate
    import shutil

    output_dir = "models_test_systemc"
    trace_path = "models_test_systemc/systemc_traces.parquet"
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    # Generate 100 configs for a quick smoke test of the SystemC pipeline.
    # MAPE on SystemC traces is higher than on roofline data because the
    # SystemC simulator includes NoC/memory stalls that create a wider,
    # more discontinuous target distribution.  Achieving <15% MAPE requires
    # 3 000+ samples and hyper-parameter tuning (Phase 2 stretch goal).
    generate_systemc_traces(
        n_samples=100,
        seed=123,
        n_workers=4,
        output_path=trace_path,
    )

    result = train_surrogate(dataset_path=trace_path, output_dir=output_dir)
    metrics = result["metrics"]
    print("SystemC surrogate metrics:", metrics)

    # This is primarily a pipeline smoke test; tolerances are generous.
    assert metrics["mean_mape"] < 200.0, f"Mean MAPE unexpectedly high: {metrics['mean_mape']}"
    assert metrics["bottleneck_accuracy"] > 50.0

    # Clean up
    shutil.rmtree(output_dir, ignore_errors=True)


if __name__ == "__main__":
    test_feature_extraction()
    test_roofline_dataset()
    test_training()
    test_onnx_export()
    test_systemc_trace_training()
    print("All surrogate tests passed!")
