"""ONNX export for the XGBoost surrogate model."""

import json
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
import onnx

from .model import SurrogateModel


def export_regressor_to_onnx(model: SurrogateModel, output_dir: str = "models") -> List[str]:
    """Export each regressor estimator to a separate ONNX file."""
    try:
        from onnxmltools import convert_xgboost
        from onnxmltools.convert.common.data_types import FloatTensorType
    except ImportError:
        raise ImportError("onnxmltools is required for ONNX export. Install with: pip install onnxmltools")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    estimators = model.regressor.estimators_
    output_names = ["throughput_gops", "latency_ms", "energy_mj"]
    paths = []

    for est, out_name in zip(estimators, output_names):
        path = output_dir / f"surrogate_regressor_{out_name}.onnx"
        n_features = len(model.feature_names)
        onnx_est = convert_xgboost(
            est,
            initial_types=[("float_input", FloatTensorType([None, n_features]))],
            target_opset=15,
        )
        onnx.save(onnx_est, path)
        print(f"Saved regressor ONNX ({out_name}) to {path}")
        paths.append(str(path))

    return paths


def export_classifier_to_onnx(model: SurrogateModel, output_path: str = "models/surrogate_classifier.onnx"):
    """Export the classifier to ONNX using onnxmltools."""
    try:
        from onnxmltools import convert_xgboost
        from onnxmltools.convert.common.data_types import FloatTensorType
    except ImportError:
        raise ImportError("onnxmltools is required for ONNX export. Install with: pip install onnxmltools")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    n_features = len(model.feature_names)
    onnx_model = convert_xgboost(
        model.classifier,
        initial_types=[("float_input", FloatTensorType([None, n_features]))],
        target_opset=15,
    )
    onnx.save(onnx_model, output_path)
    print(f"Saved classifier ONNX to {output_path}")


def export_onnx(model: SurrogateModel, output_dir: str = "models") -> Dict[str, Any]:
    """Export both regressor and classifier to ONNX."""
    output_dir = Path(output_dir)
    reg_paths = export_regressor_to_onnx(model, str(output_dir))
    clf_path = output_dir / "surrogate_classifier.onnx"
    export_classifier_to_onnx(model, str(clf_path))
    return {"regressors": reg_paths, "classifier": str(clf_path)}
