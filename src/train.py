from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split


RANDOM_STATE = 42


@dataclass(frozen=True)
class TrainPaths:
    data_path: Path = Path("data/processed/model_data.csv")
    local_model_path: Path = Path("models/best_model.joblib")


def setup_mlflow() -> None:
    """Configure MLflow tracking URI for local development."""
    default_db = Path("mlruns") / "mlflow.db"
    default_db.parent.mkdir(parents=True, exist_ok=True)
    default_uri = f"sqlite:///{default_db.resolve().as_posix()}"
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", default_uri)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("credit-risk-model")


def load_training_data(data_path: Path) -> Tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(data_path)
    if "is_high_risk" not in df.columns:
        raise ValueError("Processed dataset must include is_high_risk target column.")

    X = df.drop(columns=["is_high_risk", "CustomerId"], errors="ignore")
    y = df["is_high_risk"].astype(int)
    return X, y


def evaluate_model(y_true: pd.Series, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob),
    }


def train_and_track(X: pd.DataFrame, y: pd.Series) -> str:
    """Train, compare, and track models. Returns best model artifact URI."""
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    best_auc = -1.0
    best_run_artifact_uri = ""
    best_model = None

    model_specs = {
        "logistic_regression": (
            LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
            {
                "C": np.logspace(-2, 2, 20),
                "solver": ["lbfgs"],
            },
        ),
        "gradient_boosting": (
            GradientBoostingClassifier(random_state=RANDOM_STATE),
            {
                "n_estimators": [100, 150, 200],
                "learning_rate": [0.03, 0.05, 0.1],
                "max_depth": [2, 3, 4],
                "subsample": [0.8, 1.0],
            },
        ),
    }

    for model_name, (estimator, search_space) in model_specs.items():
        with mlflow.start_run(run_name=model_name) as run:
            search = RandomizedSearchCV(
                estimator=estimator,
                param_distributions=search_space,
                n_iter=8,
                scoring="roc_auc",
                cv=4,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )
            search.fit(X_train, y_train)

            best_estimator = search.best_estimator_
            y_pred = best_estimator.predict(X_test)
            y_prob = best_estimator.predict_proba(X_test)[:, 1]

            metrics = evaluate_model(y_test, y_pred, y_prob)

            mlflow.log_params(search.best_params_)
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(best_estimator, artifact_path="model")

            run_uri = f"runs:/{run.info.run_id}/model"
            if metrics["roc_auc"] > best_auc:
                best_auc = metrics["roc_auc"]
                best_run_artifact_uri = run_uri
                best_model = best_estimator

    if best_model is None:
        raise RuntimeError("No model was trained successfully.")

    model_dir = TrainPaths().local_model_path.parent
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, TrainPaths().local_model_path)

    return best_run_artifact_uri


def register_best_model(best_model_uri: str) -> None:
    """Register the best model in MLflow registry if supported by backend."""
    try:
        result = mlflow.register_model(best_model_uri, "credit-risk-best-model")
        print(f"Registered model version: {result.version}")
    except Exception as exc:  # noqa: BLE001
        print(f"Model registry registration skipped: {exc}")


def main() -> None:
    setup_mlflow()
    paths = TrainPaths()
    X, y = load_training_data(paths.data_path)
    best_uri = train_and_track(X, y)
    register_best_model(best_uri)
    print(f"Best model artifact URI: {best_uri}")


if __name__ == "__main__":
    main()
