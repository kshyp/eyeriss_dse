"""Training pipeline for the XGBoost surrogate model."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .model import SurrogateModel
from .roofline import generate_dataset
from .evaluate import evaluate_model


def train_surrogate(dataset_path: str = None, output_dir: str = "models") -> dict:
    """Train surrogate on roofline synthetic data or provided Parquet dataset."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if dataset_path:
        df = pd.read_parquet(dataset_path)
        print(f"Loaded dataset from {dataset_path}: {len(df)} samples")
    else:
        print("Generating synthetic roofline dataset...")
        df = generate_dataset(n_samples=15000, seed=42)
        df.to_parquet(output_dir / "roofline_dataset.parquet", index=False)
        print(f"Generated {len(df)} samples")

    feature_cols = [
        "log2_pe_count",
        "pe_freq_ghz",
        "log2_ops_per_cycle",
        "log2_sram_size_kb",
        "log2_sram_bw_gbps",
        "log2_dram_bw_gbps",
        "log10_workload_ops",
        "log10_workload_bytes",
        "operational_intensity",
        "pe_array_aspect_ratio",
        "memory_compute_ratio",
        "log2_peak_compute",
        "log10_groups",
        "log2_l1_sram_kb",
        "log10_min_latency_ms",
        "log10_unique_bytes",
        "unique_to_total_ratio",
        "l2_utilization",
        "log10_max_tile_ops",
        "log10_oh_per_pe",
        "log10_oc_per_pe",
        "log2_glb_broadcast_bw_gbps",
        "control_overhead_pct",
        "dataflow_row_stationary",
        "dataflow_weight_stationary",
        "dataflow_output_stationary",
        "log10_sram_refills",
        "log10_roofline_throughput",
        "log10_roofline_latency",
        "log10_roofline_energy",
    ]
    target_reg_cols = ["throughput_gops", "latency_ms", "energy_mj"]
    target_clf_col = "bottleneck"

    X = df[feature_cols].values
    y_reg = df[target_reg_cols].values
    y_clf = df[target_clf_col].values

    # Encode bottleneck labels
    from sklearn.preprocessing import LabelEncoder

    le = LabelEncoder()
    y_clf_enc = le.fit_transform(y_clf)

    X_train, X_test, y_reg_train, y_reg_test, y_clf_train, y_clf_test = train_test_split(
        X, y_reg, y_clf_enc, test_size=0.2, random_state=42
    )

    print("Training XGBoost surrogate...")
    start = time.time()
    model = SurrogateModel(n_estimators=400, max_depth=10, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8)
    model.fit(X_train, y_reg_train, y_clf_train, class_names=list(le.classes_))
    train_time = time.time() - start
    print(f"Training completed in {train_time:.1f} seconds")

    # Evaluate
    metrics = evaluate_model(model, X_test, y_reg_test, y_clf_test, le)
    print(json.dumps(metrics, indent=2))

    # Save metrics
    with open(output_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Save feature importances
    importances = model.feature_importances()
    with open(output_dir / "feature_importances.json", "w") as f:
        json.dump(importances, f, indent=2)

    # Plot feature importances
    try:
        import matplotlib.pyplot as plt

        sorted_imp = sorted(importances.items(), key=lambda x: x[1], reverse=True)
        names, vals = zip(*sorted_imp)
        plt.figure(figsize=(8, 5))
        plt.barh(names[::-1], vals[::-1])
        plt.xlabel("Importance")
        plt.title("Surrogate Model Feature Importances")
        plt.tight_layout()
        plt.savefig(output_dir / "feature_importances.png")
        print(f"Saved feature importance plot to {output_dir / 'feature_importances.png'}")
    except Exception as e:
        print(f"Could not plot feature importances: {e}")

    return {"model": model, "metrics": metrics, "label_encoder": le, "output_dir": output_dir}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train XGBoost surrogate model")
    parser.add_argument("--dataset", default=None, help="Path to Parquet dataset")
    parser.add_argument("--output-dir", default="models", help="Output directory")
    args = parser.parse_args()
    train_surrogate(args.dataset, args.output_dir)
