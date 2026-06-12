"""Evaluation utilities for the surrogate model."""

import numpy as np
from sklearn.preprocessing import LabelEncoder

from .model import SurrogateModel


def mean_absolute_percentage_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute MAPE with epsilon to avoid division by zero."""
    return float(np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), 1e-6))) * 100)


def evaluate_model(
    model: SurrogateModel,
    X_test: np.ndarray,
    y_reg_test: np.ndarray,
    y_clf_test: np.ndarray,
    label_encoder: LabelEncoder,
) -> dict:
    """Evaluate model on holdout test set."""
    preds = model.predict(X_test)

    mape_throughput = mean_absolute_percentage_error(y_reg_test[:, 0], preds["throughput_gops"])
    mape_latency = mean_absolute_percentage_error(y_reg_test[:, 1], preds["latency_ms"])
    mape_energy = mean_absolute_percentage_error(y_reg_test[:, 2], preds["energy_mj"])

    clf_accuracy = float(np.mean(preds["bottleneck"] == label_encoder.inverse_transform(y_clf_test)))

    return {
        "mape_throughput_gops": round(mape_throughput, 2),
        "mape_latency_ms": round(mape_latency, 2),
        "mape_energy_mj": round(mape_energy, 2),
        "bottleneck_accuracy": round(clf_accuracy * 100, 2),
        "mean_mape": round((mape_throughput + mape_latency + mape_energy) / 3, 2),
    }
