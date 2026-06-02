from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

import joblib
import mlflow
import pandas as pd


def load_model() -> object:
    """Load a model from MLflow registry, falling back to local artifact."""
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlruns/mlflow.db")
    mlflow.set_tracking_uri(tracking_uri)

    model_name = os.getenv("MLFLOW_MODEL_NAME", "credit-risk-best-model")
    model_stage = os.getenv("MLFLOW_MODEL_STAGE", "None")

    if model_stage and model_stage != "None":
        try:
            model_uri = f"models:/{model_name}/{model_stage}"
            return mlflow.pyfunc.load_model(model_uri)
        except Exception:  # noqa: BLE001
            pass

    local_path = Path(os.getenv("LOCAL_MODEL_PATH", "models/best_model.joblib"))
    if not local_path.exists():
        raise FileNotFoundError(
            "No model found in MLflow registry and local model artifact is missing."
        )

    return joblib.load(local_path)


def predict_risk_probability(model: object, features: pd.DataFrame) -> Iterable[float]:
    """Return risk probabilities for the positive class."""
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)[:, 1]
        return probabilities.tolist()

    scores = model.predict(features)
    return [float(v) for v in scores]


def recommend_loan_terms(risk_probability: float, features: pd.DataFrame) -> tuple[float, int]:
    """Generate a conservative loan amount and duration recommendation."""
    avg_value = float(features.get("num__average_value", pd.Series([0.0])).iloc[0])
    tx_count = float(features.get("num__transaction_count", pd.Series([1.0])).iloc[0])

    base_limit = max(50.0, avg_value * 0.3 + tx_count * 2.0)

    if risk_probability >= 0.7:
        return round(base_limit * 0.3, 2), 15
    if risk_probability >= 0.4:
        return round(base_limit * 0.6, 2), 30
    return round(base_limit, 2), 45
