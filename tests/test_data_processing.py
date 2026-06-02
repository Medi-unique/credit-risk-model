from __future__ import annotations

import pandas as pd

from src.data_processing import assign_high_risk_label, build_customer_features, compute_rfm_metrics


def _sample_transactions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "TransactionId": ["t1", "t2", "t3", "t4", "t5"],
            "CustomerId": ["c1", "c1", "c2", "c2", "c3"],
            "Amount": [100.0, -20.0, 200.0, 50.0, 10.0],
            "Value": [100.0, 20.0, 200.0, 50.0, 10.0],
            "ProductId": ["p1", "p2", "p1", "p3", "p4"],
            "ChannelId": ["web", "web", "mobile", "mobile", "web"],
            "ProviderId": ["prov1", "prov1", "prov2", "prov2", "prov1"],
            "FraudResult": [0, 0, 0, 1, 0],
            "CountryCode": [256, 256, 256, 256, 256],
            "PricingStrategy": [2, 2, 1, 1, 2],
            "ProductCategory": ["airtime", "data", "airtime", "utility", "utility"],
            "CurrencyCode": ["UGX", "UGX", "UGX", "UGX", "UGX"],
            "TransactionStartTime": pd.to_datetime(
                [
                    "2024-01-01 08:00:00",
                    "2024-01-15 10:00:00",
                    "2024-02-01 09:00:00",
                    "2024-02-15 11:00:00",
                    "2024-03-01 12:00:00",
                ]
            ),
        }
    )


def test_build_customer_features_has_expected_columns() -> None:
    df = _sample_transactions()
    result = build_customer_features(df)

    expected = {
        "CustomerId",
        "total_transaction_amount",
        "average_transaction_amount",
        "transaction_count",
        "std_transaction_amount",
        "total_value",
        "fraud_rate",
        "product_category",
    }
    assert expected.issubset(result.columns)
    assert result.shape[0] == 3


def test_rfm_label_is_binary_and_complete() -> None:
    df = _sample_transactions()
    rfm = compute_rfm_metrics(df)
    labeled = assign_high_risk_label(rfm)

    assert "is_high_risk" in labeled.columns
    assert set(labeled["is_high_risk"].unique()).issubset({0, 1})
    assert labeled["CustomerId"].nunique() == 3
