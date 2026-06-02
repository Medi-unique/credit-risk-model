# Credit Risk Probability Model for Alternative Data

## Business Problem
Bati Bank needs an interpretable and well-documented credit risk model for buy-now-pay-later decisions. Because no direct default label exists, we built a proxy target from RFM clustering to identify disengaged customers as high risk.

## Dataset Snapshot
- Rows: 95,662
- Columns: 16
- Unique customers: 3,742
- Fraud rate: 0.202%
- Amount mean: 6717.85
- Amount median: 1000.00
- Amount 99th percentile: 80000.00

## Key EDA Insights
1. The dataset is large enough for aggregation and segmentation.
2. The target proxy should be treated as an assumption, not ground truth.
3. Amounts are highly right-skewed, so robust feature scaling is needed.
4. Fraud is rare, so class imbalance metrics matter.
5. Channel and category concentration suggests strong behavioral signal.

## Model Comparison
Best model: **gradient_boosting** with ROC-AUC 0.999909, F1 0.992958, Accuracy 0.994660.

## Deployment and Validation
- FastAPI prediction endpoint implemented and smoke-tested.
- Docker and CI workflow are included in the repository.
- MLflow tracking is local and reproducible.

## Limitations
The proxy high-risk label is derived from behavioral clustering and may not map perfectly to true repayment default. It should be recalibrated when real repayment labels become available.
