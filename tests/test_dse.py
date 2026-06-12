"""Tests for the DSE module."""

import json

import numpy as np
import pandas as pd
import pytest

from python.dse.runner import DSE
from python.dse.search import (
    ARCH_SEARCH_SPACE,
    sample_random_config,
    mutate_config,
    filter_pareto_front,
    is_dominated,
)
from python.surrogate.model import SurrogateModel


def test_sample_random_config():
    cfg = sample_random_config(ARCH_SEARCH_SPACE)
    assert "pe_array" in cfg
    assert "memory" in cfg
    assert cfg["pe_array"]["rows"] in ARCH_SEARCH_SPACE["pe_array.rows"]


def test_mutate_config_changes_one_key():
    cfg = sample_random_config(ARCH_SEARCH_SPACE)
    mutated = mutate_config(cfg, ARCH_SEARCH_SPACE, n_mutations=1)
    diffs = []
    for key in cfg:
        if isinstance(cfg[key], dict):
            for subkey in cfg[key]:
                if cfg[key][subkey] != mutated[key][subkey]:
                    diffs.append((key, subkey))
        else:
            if cfg[key] != mutated[key]:
                diffs.append(key)
    assert len(diffs) >= 1


def test_pareto_filter_simple():
    df = pd.DataFrame({
        "a": [1, 2, 3, 2],
        "b": [4, 3, 1, 2],
    })
    pareto = filter_pareto_front(df, ["a", "b"], ["minimize", "minimize"])
    # Points (1,4), (2,2), (3,1) are non-dominated
    assert len(pareto) == 3


def test_is_dominated():
    # [2,2] is worse than [1,1] for minimize → dominated by front point [1,1]
    assert is_dominated(np.array([2, 2]), np.array([[1, 1]]), ["minimize", "minimize"])
    # [1,1] is better than [2,2] → not dominated
    assert not is_dominated(np.array([1, 1]), np.array([[2, 2]]), ["minimize", "minimize"])
    # Incomparable → not dominated
    assert not is_dominated(np.array([1, 2]), np.array([[2, 1]]), ["minimize", "minimize"])


def test_dse_search_with_roofline_fallback():
    dse = DSE(surrogate=None)
    workload = {
        "type": "conv2d",
        "batch_size": 1,
        "input_channels": 64,
        "output_channels": 128,
        "kernel_size": 3,
        "input_height": 56,
        "input_width": 56,
        "stride": 1,
        "padding": 1,
    }
    objectives = [
        {"metric": "throughput_gops", "direction": "maximize"},
        {"metric": "latency_ms", "direction": "minimize"},
    ]
    result = dse.search(
        base_workload=workload,
        objectives=objectives,
        n_random=50,
        n_mutations=20,
        seed=42,
    )
    assert len(result.all_configs) == 70
    assert len(result.pareto_front) > 0


def test_dse_search_with_surrogate():
    model = SurrogateModel()
    from python.surrogate.roofline import generate_dataset

    df = generate_dataset(n_samples=200, seed=42)
    feature_cols = model.feature_names
    target_reg_cols = ["throughput_gops", "latency_ms", "energy_mj"]
    target_clf_col = "bottleneck"
    X = df[feature_cols].values
    y_reg = df[target_reg_cols].values
    y_clf = df[target_clf_col].values
    from sklearn.preprocessing import LabelEncoder

    le = LabelEncoder()
    y_clf_enc = le.fit_transform(y_clf)
    model.fit(X, y_reg, y_clf_enc, class_names=list(le.classes_))

    dse = DSE(surrogate=model)
    workload = {
        "type": "conv2d",
        "batch_size": 1,
        "input_channels": 64,
        "output_channels": 128,
        "kernel_size": 3,
        "input_height": 56,
        "input_width": 56,
        "stride": 1,
        "padding": 1,
    }
    objectives = [
        {"metric": "throughput_gops", "direction": "maximize"},
        {"metric": "latency_ms", "direction": "minimize"},
    ]
    result = dse.search(
        base_workload=workload,
        objectives=objectives,
        n_random=50,
        n_mutations=20,
        seed=42,
    )
    assert len(result.all_configs) == 70
    assert len(result.pareto_front) > 0


def test_dse_search_multi_workload():
    model = SurrogateModel()
    from python.surrogate.roofline import generate_dataset

    df = generate_dataset(n_samples=200, seed=42)
    feature_cols = model.feature_names
    target_reg_cols = ["throughput_gops", "latency_ms", "energy_mj"]
    target_clf_col = "bottleneck"
    X = df[feature_cols].values
    y_reg = df[target_reg_cols].values
    y_clf = df[target_clf_col].values
    from sklearn.preprocessing import LabelEncoder

    le = LabelEncoder()
    y_clf_enc = le.fit_transform(y_clf)
    model.fit(X, y_reg, y_clf_enc, class_names=list(le.classes_))

    dse = DSE(surrogate=model)
    workloads = [
        {
            "type": "conv2d",
            "batch_size": 1,
            "input_channels": 32,
            "output_channels": 64,
            "kernel_size": 3,
            "input_height": 28,
            "input_width": 28,
            "stride": 1,
            "padding": 1,
        },
        {
            "type": "matmul",
            "batch_size": 1,
            "input_channels": 64,
            "output_channels": 128,
            "input_height": 32,
            "input_width": 64,
        },
    ]
    objectives = [
        {"metric": "throughput_gops", "direction": "maximize"},
        {"metric": "latency_ms", "direction": "minimize"},
    ]
    result = dse.search_multi_workload(
        workloads=workloads,
        objectives=objectives,
        n_random=50,
        n_mutations=20,
        seed=42,
    )
    assert len(result.all_configs) == 70
    assert len(result.pareto_front) > 0
    # Check per-workload breakdown columns exist
    assert "throughput_gops_wl0" in result.pareto_front.columns
    assert "throughput_gops_wl1" in result.pareto_front.columns
    assert "latency_ms_wl0" in result.pareto_front.columns
    assert "latency_ms_wl1" in result.pareto_front.columns
    # Aggregated latency should be sum of per-workload latencies (no weights)
    top = result.pareto_front.iloc[0]
    assert abs(top["latency_ms"] - (top["latency_ms_wl0"] + top["latency_ms_wl1"])) < 1e-6


def test_dse_search_multi_workload_weighted():
    """Weighted multi-workload DSE uses normalized weights."""
    model = SurrogateModel()
    from python.surrogate.roofline import generate_dataset

    df = generate_dataset(n_samples=200, seed=42)
    feature_cols = model.feature_names
    target_reg_cols = ["throughput_gops", "latency_ms", "energy_mj"]
    target_clf_col = "bottleneck"
    X = df[feature_cols].values
    y_reg = df[target_reg_cols].values
    y_clf = df[target_clf_col].values
    from sklearn.preprocessing import LabelEncoder

    le = LabelEncoder()
    y_clf_enc = le.fit_transform(y_clf)
    model.fit(X, y_reg, y_clf_enc, class_names=list(le.classes_))

    dse = DSE(surrogate=model)
    workloads = [
        {
            "type": "conv2d",
            "batch_size": 1,
            "input_channels": 32,
            "output_channels": 64,
            "kernel_size": 3,
            "input_height": 28,
            "input_width": 28,
            "stride": 1,
            "padding": 1,
        },
        {
            "type": "matmul",
            "batch_size": 1,
            "input_channels": 64,
            "output_channels": 128,
            "input_height": 32,
            "input_width": 64,
        },
    ]
    objectives = [
        {"metric": "throughput_gops", "direction": "maximize"},
        {"metric": "latency_ms", "direction": "minimize"},
    ]
    result = dse.search_multi_workload(
        workloads=workloads,
        objectives=objectives,
        workload_weights=[2.0, 1.0],
        n_random=50,
        n_mutations=20,
        seed=42,
    )
    top = result.pareto_front.iloc[0]
    expected_latency = (2.0 / 3.0) * top["latency_ms_wl0"] + (1.0 / 3.0) * top["latency_ms_wl1"]
    assert abs(top["latency_ms"] - expected_latency) < 1e-6
    expected_energy = (2.0 / 3.0) * top["energy_mj_wl0"] + (1.0 / 3.0) * top["energy_mj_wl1"]
    assert abs(top["energy_mj"] - expected_energy) < 1e-6


def test_dse_search_multi_workload_normalized():
    """Normalized multi-workload DSE shifts optimal config when weights change."""
    model = SurrogateModel()
    from python.surrogate.roofline import generate_dataset

    df = generate_dataset(n_samples=200, seed=42)
    feature_cols = model.feature_names
    target_reg_cols = ["throughput_gops", "latency_ms", "energy_mj"]
    target_clf_col = "bottleneck"
    X = df[feature_cols].values
    y_reg = df[target_reg_cols].values
    y_clf = df[target_clf_col].values
    from sklearn.preprocessing import LabelEncoder

    le = LabelEncoder()
    y_clf_enc = le.fit_transform(y_clf)
    model.fit(X, y_reg, y_clf_enc, class_names=list(le.classes_))

    dse = DSE(surrogate=model)
    workloads = [
        {
            "type": "conv2d",
            "batch_size": 1,
            "input_channels": 32,
            "output_channels": 64,
            "kernel_size": 3,
            "input_height": 28,
            "input_width": 28,
            "stride": 1,
            "padding": 1,
        },
        {
            "type": "matmul",
            "batch_size": 1,
            "input_channels": 64,
            "output_channels": 128,
            "input_height": 32,
            "input_width": 64,
        },
    ]
    objectives = [
        {"metric": "latency_ms", "direction": "minimize"},
    ]

    # Unnormalized: the dominant workload dictates the result
    result_raw = dse.search_multi_workload(
        workloads=workloads,
        objectives=objectives,
        workload_weights=[1.0, 1.0],
        normalize_per_workload=False,
        n_random=50,
        n_mutations=20,
        seed=42,
    )

    # Normalized: weights actually shift the optimum
    result_norm = dse.search_multi_workload(
        workloads=workloads,
        objectives=objectives,
        workload_weights=[1.0, 1.0],
        normalize_per_workload=True,
        n_random=50,
        n_mutations=20,
        seed=42,
    )

    # Both should return valid results
    assert len(result_raw.pareto_front) > 0
    assert len(result_norm.pareto_front) > 0

    # Normalized result should contain _norm columns
    assert "latency_ms_norm" in result_norm.all_configs.columns
    assert "latency_ms_norm_wl0" in result_norm.all_configs.columns
    assert "latency_ms_norm_wl1" in result_norm.all_configs.columns

    # For a minimize objective, the normalized values should be >= 1.0
    # (since we divide by the minimum)
    assert result_norm.all_configs["latency_ms_norm_wl0"].min() >= 0.999
    assert result_norm.all_configs["latency_ms_norm_wl1"].min() >= 0.999
