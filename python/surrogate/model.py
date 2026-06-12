"""XGBoost surrogate model wrapper."""

from typing import List, Dict, Any, Tuple
import numpy as np
from xgboost import XGBRegressor, XGBClassifier
from sklearn.multioutput import MultiOutputRegressor
import json

from .features import extract_features


class SurrogateModel:
    def __init__(self, n_estimators: int = 400, max_depth: int = 10, learning_rate: float = 0.05,
                 subsample: float = 0.8, colsample_bytree: float = 0.8):
        self.regressor = MultiOutputRegressor(
            XGBRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                learning_rate=learning_rate,
                subsample=subsample,
                colsample_bytree=colsample_bytree,
                objective="reg:squarederror",
                n_jobs=-1,
                random_state=42,
            )
        )
        self.classifier = XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            objective="multi:softprob",
            num_class=3,
            n_jobs=-1,
            random_state=42,
        )
        self.feature_names = [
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
        self.bottleneck_classes = ["compute", "memory", "noc"]
        self._log_transform_indices = [0, 1, 2]  # throughput_gops, latency_ms, energy_mj

    def _transform_y(self, y: np.ndarray) -> np.ndarray:
        y_t = y.copy()
        for idx in self._log_transform_indices:
            y_t[:, idx] = np.log(np.maximum(y_t[:, idx], 1e-9))
        return y_t

    def _inverse_transform_y(self, y: np.ndarray) -> np.ndarray:
        y_it = y.copy()
        for idx in self._log_transform_indices:
            y_it[:, idx] = np.exp(y_it[:, idx])
        return y_it

    def fit(self, X: np.ndarray, y_reg: np.ndarray, y_clf: np.ndarray, class_names: list = None) -> "SurrogateModel":
        """Train regressor and classifier."""
        y_reg_t = self._transform_y(y_reg)
        self.regressor.fit(X, y_reg_t)
        self.classifier.fit(X, y_clf)
        if class_names is not None:
            self._class_names = class_names
        else:
            self._class_names = [str(c) for c in self.classifier.classes_]
        return self

    def predict(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        """Predict regression targets and bottleneck class."""
        y_reg_t = self.regressor.predict(X)
        y_reg = self._inverse_transform_y(y_reg_t)
        y_clf_proba = self.classifier.predict_proba(X)
        y_clf_idx = np.argmax(y_clf_proba, axis=1)
        y_clf = np.array([self._class_names[i] for i in y_clf_idx])
        return {
            "throughput_gops": y_reg[:, 0],
            "latency_ms": y_reg[:, 1],
            "energy_mj": y_reg[:, 2],
            "bottleneck": y_clf,
        }

    def predict_config(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """Predict from a raw architecture config dict."""
        import math
        from .roofline import roofline_predict

        features = extract_features(config)
        roof = roofline_predict(config)
        features.extend([
            math.log10(max(roof["throughput_gops"], 1.0)),
            math.log10(max(roof["latency_ms"], 0.001)),
            math.log10(max(roof["energy_mj"], 0.001)),
        ])
        X = np.array([features])
        preds = self.predict(X)
        return {
            "throughput_gops": float(preds["throughput_gops"][0]),
            "latency_ms": float(preds["latency_ms"][0]),
            "energy_mj": float(preds["energy_mj"][0]),
            "bottleneck": str(preds["bottleneck"][0]),
        }

    def feature_importances(self) -> Dict[str, float]:
        """Return average feature importance across regression estimators."""
        importances = np.zeros(len(self.feature_names))
        for estimator in self.regressor.estimators_:
            importances += estimator.feature_importances_
        importances /= len(self.regressor.estimators_)
        return dict(zip(self.feature_names, importances.tolist()))
