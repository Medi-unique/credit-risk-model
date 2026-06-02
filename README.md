# Credit Risk Probability Model for Alternative Data

An end-to-end implementation for building, deploying, and automating a credit risk model for buy-now-pay-later decisions.

## Project Structure

- .github/workflows/ci.yml
- data/raw and data/processed
- notebooks/eda.ipynb
- src/data_processing.py
- src/train.py
- src/predict.py
- src/api/main.py
- src/api/pydantic_models.py
- tests/test_data_processing.py
- Dockerfile
- docker-compose.yml

## Credit Scoring Business Understanding

### 1) Basel II and model design expectations

Basel II places strong emphasis on reliable risk measurement, transparency, and governance. In practical modeling terms, this means the bank should prefer methods and workflows that are auditable, reproducible, and explainable to risk committees and regulators.

This directly affects implementation choices:
- The modeling pipeline must be deterministic and versioned.
- Inputs, transformations, metrics, and model artifacts must be documented and traceable.
- Monitoring and periodic validation must be feasible after deployment.

For this reason, this project includes experiment tracking, reproducible preprocessing, and clear separation between data processing, training, and inference code.

### 2) Why a proxy default variable is needed and its risk

The source transactions do not include an explicit loan default label. A supervised credit model cannot be trained without a target, so a proxy is required. Here, we derive an is_high_risk label using customer behavior (RFM segmentation).

Business risks introduced by proxy targets include:
- Label noise: proxy behavior may not perfectly map to real repayment behavior.
- Segment bias: underrepresented groups may be misclassified if behavioral patterns differ.
- Policy drift: behavior-risk relationships can change over time.

Mitigations used in this project:
- Explicit documentation of proxy assumptions.
- Cluster-profile review before assigning high-risk label.
- Ongoing monitoring and periodic recalibration.

### 3) Interpretable vs high-performance model trade-offs

Logistic Regression with WoE/IV is easier to interpret and justify, making it strong for governance and scorecards. Gradient Boosting often yields better predictive performance but is less transparent.

In a regulated context, trade-offs are:
- Interpretability: Logistic Regression is stronger.
- Raw predictive power: Gradient Boosting is often stronger.
- Governance burden: higher for complex models.
- Change-management complexity: higher for complex models.

This project compares both families and logs evidence to support a defensible final model decision.

## Quick Start

1. Create and activate a Python environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Place raw data CSV file in data/raw.
4. Run processing:

```bash
python -m src.data_processing
```

5. Train models:

```bash
python -m src.train
```

6. Serve API:

```bash
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
```
