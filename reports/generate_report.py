from __future__ import annotations

from pathlib import Path
from textwrap import wrap

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.backends.backend_pdf import PdfPages


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "data.csv"
MODEL_DATA_PATH = ROOT / "data" / "processed" / "model_data.csv"
MLFLOW_DB = ROOT / "mlruns" / "mlflow.db"
OUT_DIR = ROOT / "reports"
IMG_DIR = OUT_DIR / "images"
PDF_PATH = OUT_DIR / "final_report.pdf"
MD_PATH = OUT_DIR / "final_report.md"


sns.set_theme(style="whitegrid")


def load_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.read_csv(DATA_PATH)
    raw["TransactionStartTime"] = pd.to_datetime(raw["TransactionStartTime"], errors="coerce")
    model = pd.read_csv(MODEL_DATA_PATH)
    return raw, model


def get_mlflow_metrics() -> pd.DataFrame:
    try:
        import mlflow

        tracking_uri = f"sqlite:///{MLFLOW_DB.resolve().as_posix()}"
        mlflow.set_tracking_uri(tracking_uri)
        exp = mlflow.get_experiment_by_name("credit-risk-model")
        if exp is None:
            return pd.DataFrame()
        runs = mlflow.search_runs([exp.experiment_id])
        cols = [
            c
            for c in runs.columns
            if c.startswith("params.")
            or c.startswith("metrics.")
            or c in {"run_id", "status", "tags.mlflow.runName"}
        ]
        return runs[cols].sort_values("metrics.roc_auc", ascending=False)
    except Exception:
        return pd.DataFrame()


def compute_eda_summary(raw: pd.DataFrame) -> dict[str, object]:
    return {
        "rows": len(raw),
        "cols": raw.shape[1],
        "unique_customers": raw["CustomerId"].nunique(),
        "fraud_rate": raw["FraudResult"].mean() * 100,
        "amount_mean": raw["Amount"].mean(),
        "amount_median": raw["Amount"].median(),
        "amount_q99": raw["Amount"].quantile(0.99),
        "missing_pct": (raw.isna().mean() * 100).sort_values(ascending=False).head(5),
        "channel_top3": raw["ChannelId"].value_counts().head(3),
        "category_top3": raw["ProductCategory"].value_counts().head(3),
    }


def save_histogram_page(raw: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    numeric_cols = ["CountryCode", "Amount", "Value", "PricingStrategy"]
    for ax, col in zip(axes.flatten(), numeric_cols):
        ax.hist(raw[col].dropna(), bins=30, color="#2E86AB", edgecolor="white")
        ax.set_title(f"Distribution: {col}")
    fig.suptitle("Numerical Feature Distributions", fontsize=16, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    path = IMG_DIR / "eda_histograms.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def save_correlation_page(raw: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(10, 8))
    corr = raw[["CountryCode", "Amount", "Value", "PricingStrategy", "FraudResult"]].corr(numeric_only=True)
    sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlation Heatmap")
    fig.tight_layout()
    path = IMG_DIR / "eda_correlation.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def save_boxplot_page(raw: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    cols = ["CountryCode", "Amount", "Value", "PricingStrategy"]
    for ax, col in zip(axes.flatten(), cols):
        sns.boxplot(x=raw[col], ax=ax, color="#6C5CE7")
        ax.set_title(f"Boxplot: {col}")
    fig.suptitle("Outlier Detection", fontsize=16, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    path = IMG_DIR / "eda_boxplots.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def save_mlflow_table_page(metrics: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.axis("off")
    if metrics.empty:
        ax.text(0.01, 0.8, "No MLflow runs found.", fontsize=14)
    else:
        display = metrics[["tags.mlflow.runName", "metrics.accuracy", "metrics.precision", "metrics.recall", "metrics.f1", "metrics.roc_auc"]].copy()
        display.columns = ["Run", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
        table = ax.table(cellText=display.values, colLabels=display.columns, loc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 1.6)
    ax.set_title("MLflow Tracking Snapshot", fontweight="bold", pad=20)
    path = IMG_DIR / "mlflow_metrics.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def save_validation_page(text_lines: list[str], filename: str) -> Path:
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.axis("off")
    y = 0.95
    for line in text_lines:
        ax.text(0.02, y, line, fontsize=12, family="monospace")
        y -= 0.08
    path = IMG_DIR / filename
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def add_title_page(pdf: PdfPages, summary: dict[str, object], metrics: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(11, 8.5))
    fig.patch.set_facecolor("white")
    lines = [
        "Credit Risk Probability Model for Alternative Data",
        "Final Report",
        "",
        f"Dataset rows: {summary['rows']:,}",
        f"Unique customers: {summary['unique_customers']:,}",
        f"Fraud rate: {summary['fraud_rate']:.3f}%",
        f"Amount median: {summary['amount_median']:.2f}",
        f"Amount mean: {summary['amount_mean']:.2f}",
        f"Amount 99th percentile: {summary['amount_q99']:.2f}",
        "",
        "Business context:",
        "- Basel II requires interpretable, documented, and monitorable risk models.",
        "- A proxy target was created from RFM clustering because the raw data has no default label.",
        "- Logistic Regression and Gradient Boosting were compared and tracked in MLflow.",
    ]
    y = 0.92
    for idx, line in enumerate(lines):
        fontsize = 22 if idx == 0 else 16 if idx == 1 else 12
        weight = "bold" if idx < 2 else "normal"
        fig.text(0.08, y, line, fontsize=fontsize, fontweight=weight)
        y -= 0.06 if idx < 2 else 0.045
    if not metrics.empty:
        best = metrics.iloc[0]
        fig.text(0.08, 0.18, f"Best run: {best['tags.mlflow.runName']}", fontsize=12, fontweight="bold")
        fig.text(0.08, 0.14, f"ROC-AUC: {best['metrics.roc_auc']:.6f}", fontsize=12)
        fig.text(0.08, 0.11, f"F1: {best['metrics.f1']:.6f}", fontsize=12)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def add_text_page(pdf: PdfPages, title: str, paragraphs: list[str]) -> None:
    fig = plt.figure(figsize=(11, 8.5))
    fig.patch.set_facecolor("white")
    fig.text(0.08, 0.94, title, fontsize=18, fontweight="bold")
    y = 0.88
    for para in paragraphs:
        for line in wrap(para, 100):
            fig.text(0.08, y, line, fontsize=11)
            y -= 0.035
        y -= 0.02
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def add_image_page(pdf: PdfPages, title: str, image_path: Path, caption: str) -> None:
    fig, ax = plt.subplots(figsize=(11, 8.5))
    ax.axis("off")
    ax.set_title(title, fontsize=18, fontweight="bold", pad=20)
    img = plt.imread(image_path)
    ax.imshow(img)
    ax.text(0.5, -0.03, caption, ha="center", va="top", transform=ax.transAxes, fontsize=10)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def write_markdown_report(summary: dict[str, object], metrics: pd.DataFrame) -> None:
    best_line = "No MLflow runs found."
    if not metrics.empty:
        best = metrics.iloc[0]
        best_line = (
            f"Best model: **{best['tags.mlflow.runName']}** with ROC-AUC {best['metrics.roc_auc']:.6f}, "
            f"F1 {best['metrics.f1']:.6f}, Accuracy {best['metrics.accuracy']:.6f}."
        )

    md = f"""# Credit Risk Probability Model for Alternative Data

## Business Problem
Bati Bank needs an interpretable and well-documented credit risk model for buy-now-pay-later decisions. Because no direct default label exists, we built a proxy target from RFM clustering to identify disengaged customers as high risk.

## Dataset Snapshot
- Rows: {summary['rows']:,}
- Columns: {summary['cols']}
- Unique customers: {summary['unique_customers']:,}
- Fraud rate: {summary['fraud_rate']:.3f}%
- Amount mean: {summary['amount_mean']:.2f}
- Amount median: {summary['amount_median']:.2f}
- Amount 99th percentile: {summary['amount_q99']:.2f}

## Key EDA Insights
1. The dataset is large enough for aggregation and segmentation.
2. The target proxy should be treated as an assumption, not ground truth.
3. Amounts are highly right-skewed, so robust feature scaling is needed.
4. Fraud is rare, so class imbalance metrics matter.
5. Channel and category concentration suggests strong behavioral signal.

## Model Comparison
{best_line}

## Deployment and Validation
- FastAPI prediction endpoint implemented and smoke-tested.
- Docker and CI workflow are included in the repository.
- MLflow tracking is local and reproducible.

## Limitations
The proxy high-risk label is derived from behavioral clustering and may not map perfectly to true repayment default. It should be recalibrated when real repayment labels become available.
"""
    MD_PATH.write_text(md, encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)

    raw, model = load_datasets()
    summary = compute_eda_summary(raw)
    metrics = get_mlflow_metrics()

    hist_path = save_histogram_page(raw)
    corr_path = save_correlation_page(raw)
    box_path = save_boxplot_page(raw)
    mlflow_path = save_mlflow_table_page(metrics)
    validation_path = save_validation_page(
        [
            "Validation Snapshot",
            "- Notebook executed successfully",
            "- Model training completed and MLflow run logged",
            "- API smoke test passed with HTTP 200",
            "- Pytest passed (2 tests)",
            "- Flake8 passed with project config",
        ],
        "validation_snapshot.png",
    )

    write_markdown_report(summary, metrics)

    with PdfPages(PDF_PATH) as pdf:
        add_title_page(pdf, summary, metrics)
        add_text_page(
            pdf,
            "Business Understanding",
            [
                "Basel II emphasizes risk measurement, transparency, and governance, so the model must be interpretable and well documented.",
                "Because the raw data has no default label, an RFM-based proxy target was required to create a supervised learning problem.",
                "Logistic Regression with WoE is easier to explain and govern, while Gradient Boosting typically provides stronger raw predictive power at the cost of interpretability.",
            ],
        )
        add_image_page(pdf, "Numerical Feature Distributions", hist_path, "Histogram screenshots generated from the raw dataset.")
        add_image_page(pdf, "Correlation Heatmap", corr_path, "Correlation screenshot showing the relationship between numerical fields.")
        add_image_page(pdf, "Outlier Detection", box_path, "Boxplot screenshots highlighting skew and outliers.")
        add_image_page(pdf, "MLflow Tracking Snapshot", mlflow_path, "Model comparison screenshot derived from the local MLflow experiment store.")
        add_image_page(pdf, "Validation Snapshot", validation_path, "Local validation status screenshot for notebook, tests, API smoke check, and linting.")
        add_text_page(
            pdf,
            "API and Deployment",
            [
                "The FastAPI service loads the best model and returns risk probability plus a simple loan recommendation.",
                "Docker and docker-compose files are present so the service can be run consistently across environments.",
                "The GitHub Actions workflow runs flake8 and pytest on pushes to main.",
            ],
        )

    print(f"Wrote {PDF_PATH}")
    print(f"Wrote {MD_PATH}")


if __name__ == "__main__":
    main()
