from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


RANDOM_STATE = 42


@dataclass(frozen=True)
class ProcessingPaths:
    raw_data: Path = Path("data/raw/data.csv")
    processed_data: Path = Path("data/processed/model_data.csv")
    preprocessor: Path = Path("data/processed/preprocessor.joblib")


def load_raw_data(raw_path: Path) -> pd.DataFrame:
    """Load the raw transaction dataset."""
    df = pd.read_csv(raw_path)
    if "TransactionStartTime" in df.columns:
        df["TransactionStartTime"] = pd.to_datetime(df["TransactionStartTime"], errors="coerce")
    return df


def build_customer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate transaction-level data into one row per customer."""
    if "CustomerId" not in df.columns:
        raise ValueError("Input data must include CustomerId.")

    frame = df.copy()
    frame["AbsAmount"] = frame["Amount"].abs()
    frame["txn_hour"] = frame["TransactionStartTime"].dt.hour
    frame["txn_day"] = frame["TransactionStartTime"].dt.day
    frame["txn_month"] = frame["TransactionStartTime"].dt.month
    frame["txn_year"] = frame["TransactionStartTime"].dt.year

    agg = (
        frame.groupby("CustomerId", dropna=False)
        .agg(
            total_transaction_amount=("Amount", "sum"),
            average_transaction_amount=("Amount", "mean"),
            transaction_count=("TransactionId", "count"),
            std_transaction_amount=("Amount", "std"),
            total_value=("Value", "sum"),
            average_value=("Value", "mean"),
            max_value=("Value", "max"),
            min_value=("Value", "min"),
            average_txn_hour=("txn_hour", "mean"),
            average_txn_day=("txn_day", "mean"),
            average_txn_month=("txn_month", "mean"),
            latest_txn_year=("txn_year", "max"),
            unique_products=("ProductId", "nunique"),
            unique_channels=("ChannelId", "nunique"),
            unique_providers=("ProviderId", "nunique"),
            fraud_rate=("FraudResult", "mean"),
            country_code=("CountryCode", "first"),
            pricing_strategy=("PricingStrategy", "first"),
            product_category=("ProductCategory", lambda s: s.mode().iat[0] if not s.mode().empty else np.nan),
            channel_id=("ChannelId", lambda s: s.mode().iat[0] if not s.mode().empty else np.nan),
            provider_id=("ProviderId", lambda s: s.mode().iat[0] if not s.mode().empty else np.nan),
            currency_code=("CurrencyCode", "first"),
        )
        .reset_index()
    )

    agg["std_transaction_amount"] = agg["std_transaction_amount"].fillna(0.0)
    return agg


def compute_information_value(
    frame: pd.DataFrame,
    feature_cols: Iterable[str],
    target_col: str = "is_high_risk",
) -> pd.DataFrame:
    """Compute a simple Information Value summary for selected categorical features."""
    records = []
    epsilon = 1e-9

    for col in feature_cols:
        if col not in frame.columns:
            continue

        grouped = frame.groupby(col, dropna=False)[target_col].agg(["count", "sum"])
        grouped = grouped.rename(columns={"sum": "bad"})
        grouped["good"] = grouped["count"] - grouped["bad"]

        total_bad = grouped["bad"].sum()
        total_good = grouped["good"].sum()
        if total_bad == 0 or total_good == 0:
            records.append({"feature": col, "iv": 0.0})
            continue

        grouped["dist_bad"] = (grouped["bad"] + epsilon) / (total_bad + epsilon)
        grouped["dist_good"] = (grouped["good"] + epsilon) / (total_good + epsilon)
        grouped["woe"] = np.log(grouped["dist_good"] / grouped["dist_bad"])
        grouped["iv_comp"] = (grouped["dist_good"] - grouped["dist_bad"]) * grouped["woe"]

        records.append({"feature": col, "iv": float(grouped["iv_comp"].sum())})

    return pd.DataFrame(records).sort_values("iv", ascending=False)


def add_woe_encoded_features(
    frame: pd.DataFrame,
    target_col: str = "is_high_risk",
    categorical_cols: Iterable[str] = ("product_category", "channel_id", "provider_id", "currency_code"),
) -> pd.DataFrame:
    """Add WoE-encoded columns for scorecard-style modeling."""
    try:
        from category_encoders.woe import WOEEncoder
    except Exception:  # noqa: BLE001
        return frame

    available = [c for c in categorical_cols if c in frame.columns]
    if not available:
        return frame

    encoded_frame = frame.copy()
    encoder = WOEEncoder(cols=available)
    encoded = encoder.fit_transform(encoded_frame[available], encoded_frame[target_col])

    for col in available:
        encoded_frame[f"woe_{col}"] = encoded[col]

    return encoded_frame


def compute_rfm_metrics(df: pd.DataFrame, snapshot_date: pd.Timestamp | None = None) -> pd.DataFrame:
    """Compute recency, frequency, and monetary values per customer."""
    if snapshot_date is None:
        snapshot_date = df["TransactionStartTime"].max() + pd.Timedelta(days=1)

    grouped = (
        df.groupby("CustomerId", dropna=False)
        .agg(
            last_txn=("TransactionStartTime", "max"),
            frequency=("TransactionId", "count"),
            monetary=("Value", "sum"),
        )
        .reset_index()
    )
    grouped["recency"] = (snapshot_date - grouped["last_txn"]).dt.days
    return grouped[["CustomerId", "recency", "frequency", "monetary"]]


def assign_high_risk_label(rfm: pd.DataFrame, random_state: int = RANDOM_STATE) -> pd.DataFrame:
    """Cluster RFM metrics and assign high-risk proxy segment."""
    scaler = StandardScaler()
    rfm_scaled = scaler.fit_transform(rfm[["recency", "frequency", "monetary"]])

    kmeans = KMeans(n_clusters=3, n_init=20, random_state=random_state)
    clusters = kmeans.fit_predict(rfm_scaled)

    labeled = rfm.copy()
    labeled["cluster"] = clusters

    cluster_profile = labeled.groupby("cluster")[["recency", "frequency", "monetary"]].mean()
    high_risk_cluster = (
        cluster_profile.assign(risk_score=cluster_profile["recency"] - cluster_profile["frequency"] - cluster_profile["monetary"])  # noqa: E501
        ["risk_score"]
        .idxmax()
    )

    labeled["is_high_risk"] = (labeled["cluster"] == high_risk_cluster).astype(int)
    return labeled[["CustomerId", "is_high_risk", "recency", "frequency", "monetary"]]


def build_feature_pipeline(feature_frame: pd.DataFrame) -> Tuple[Pipeline, list[str], list[str]]:
    """Build a preprocessing pipeline for model training and serving."""
    categorical_cols = [
        col
        for col in ["product_category", "channel_id", "provider_id", "currency_code"]
        if col in feature_frame.columns
    ]

    numeric_cols = [
        col
        for col in feature_frame.columns
        if col not in categorical_cols and col not in {"CustomerId", "is_high_risk"}
    ]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, categorical_cols),
        ]
    )

    pipeline = Pipeline(steps=[("preprocessor", preprocessor)])
    return pipeline, numeric_cols, categorical_cols


def prepare_model_data(raw_path: Path, processed_path: Path, preprocessor_path: Path) -> pd.DataFrame:
    """Run full feature engineering and produce model-ready data."""
    raw_df = load_raw_data(raw_path)
    features = build_customer_features(raw_df)

    rfm = compute_rfm_metrics(raw_df)
    target = assign_high_risk_label(rfm)

    merged = features.merge(target, on="CustomerId", how="left")
    merged = add_woe_encoded_features(merged)

    iv_summary = compute_information_value(merged, ["product_category", "channel_id", "provider_id", "currency_code"])

    pipeline, _, _ = build_feature_pipeline(merged)

    X = merged.drop(columns=["is_high_risk"])
    y = merged["is_high_risk"].astype(int)

    transformed = pipeline.fit_transform(X)
    feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()

    model_df = pd.DataFrame(transformed, columns=feature_names)
    model_df["is_high_risk"] = y.to_numpy()
    model_df["CustomerId"] = merged["CustomerId"].to_numpy()

    processed_path.parent.mkdir(parents=True, exist_ok=True)
    model_df.to_csv(processed_path, index=False)
    joblib.dump(pipeline, preprocessor_path)
    iv_summary.to_csv(processed_path.parent / "iv_summary.csv", index=False)

    return model_df


def main() -> None:
    paths = ProcessingPaths()
    prepare_model_data(paths.raw_data, paths.processed_data, paths.preprocessor)
    print(f"Processed data saved to: {paths.processed_data}")


if __name__ == "__main__":
    main()
