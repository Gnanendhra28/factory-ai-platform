# src/pipeline/imbalance_pipeline.py
from __future__ import annotations

import logging
from pathlib import Path
from typing import Tuple

import pandas as pd

from src.config.settings import (
    ID_COLUMNS,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_COLUMN_CANDIDATES,
    ensure_directories,
)
from src.evaluation.model_factory import build_model_pipelines
from src.imbalance import ImbalanceEvaluator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def infer_target_column(df: pd.DataFrame) -> str:
    """
    Infer the binary target column from known candidates.
    """
    for candidate in TARGET_COLUMN_CANDIDATES:
        if candidate in df.columns:
            return candidate
    raise KeyError(
        f"Could not infer target column. Tried: {TARGET_COLUMN_CANDIDATES}"
    )


def prepare_dataset(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Prepare features and target for imbalance experiments.
    """
    target_column = infer_target_column(df)
    drop_columns = [c for c in ID_COLUMNS if c in df.columns]

    X = df.drop(columns=[target_column] + drop_columns, errors="ignore")
    y = df[target_column].astype(int)

    if X.empty:
        raise ValueError("Feature dataframe is empty after preprocessing.")

    return X, y


def run() -> None:
    """
    Imbalance handling pipeline:
    1. Load processed dataset
    2. Build all candidate model pipelines
    3. Evaluate every model under every imbalance strategy
    4. Save ranked comparison reports
    """
    ensure_directories()

    dataset_path = PROCESSED_DATA_DIR / "processed_ai4i.csv"
    if not dataset_path.exists():
        raise FileNotFoundError(f"Processed dataset not found at: {dataset_path}")

    logger.info("Loading processed dataset from %s", dataset_path)
    df = pd.read_csv(dataset_path)
    logger.info("Dataset shape: %s", df.shape)

    X, y = prepare_dataset(df)
    logger.info("Feature shape: %s", X.shape)
    logger.info("Target distribution: %s", y.value_counts().to_dict())

    logger.info("Building model pipelines")
    models = build_model_pipelines(X, random_state=RANDOM_STATE)

    logger.info("Running imbalance experiments")
    evaluator = ImbalanceEvaluator(
        n_splits=5,
        random_state=RANDOM_STATE,
    )

    comparison_df = evaluator.evaluate(
        models=models,
        X=X,
        y=y,
    )

    # Rank by business-relevant metrics first.
    comparison_df = comparison_df.sort_values(
        by=[
            "mean_f1",
            "mean_roc_auc",
            "mean_recall",
            "mean_balanced_accuracy",
            "mean_precision",
            "mean_accuracy",
        ],
        ascending=False,
    )

    reports_dir = REPORTS_DIR
    reports_dir.mkdir(parents=True, exist_ok=True)

    comparison_path = reports_dir / "imbalance_comparison.csv"
    comparison_df.to_csv(comparison_path, index=False)

    # Best strategy per model.
    best_by_model = (
        comparison_df.sort_values(
            by=[
                "model_name",
                "mean_f1",
                "mean_roc_auc",
                "mean_recall",
                "mean_balanced_accuracy",
                "mean_precision",
                "mean_accuracy",
            ],
            ascending=[True, False, False, False, False, False, False],
        )
        .groupby("model_name", as_index=False)
        .head(1)
        .reset_index(drop=True)
    )

    best_strategy_path = reports_dir / "best_sampling_strategy.csv"
    best_by_model.to_csv(best_strategy_path, index=False)

    # Simple HTML report for quick review.
    html_path = reports_dir / "sampling_performance.html"
    html_content = f"""
    <!doctype html>
    <html lang="en">
    <head>
        <meta charset="utf-8">
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <title>SmartFactory AI - Imbalance Comparison</title>
        <style>
            body {{
                font-family: Arial, sans-serif;
                margin: 0;
                padding: 32px;
                background: #f7f7f7;
            }}
            .container {{
                max-width: 1200px;
                margin: 0 auto;
                background: #fff;
                padding: 28px;
                border-radius: 16px;
                box-shadow: 0 8px 30px rgba(0,0,0,0.08);
            }}
            h1, h2 {{
                margin-top: 0;
            }}
            .table {{
                width: 100%;
                border-collapse: collapse;
                margin-bottom: 24px;
            }}
            .table th, .table td {{
                border: 1px solid #e5e7eb;
                padding: 10px;
                text-align: left;
            }}
            .table th {{
                background: #f3f4f6;
            }}
            code {{
                background: #f3f4f6;
                padding: 2px 6px;
                border-radius: 6px;
            }}
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Imbalance Strategy Comparison</h1>
            <h2>All Experiments</h2>
            {comparison_df.to_html(index=False, classes="table", border=0)}
            <h2>Best Strategy Per Model</h2>
            {best_by_model.to_html(index=False, classes="table", border=0)}
        </div>
    </body>
    </html>
    """
    html_path.write_text(html_content, encoding="utf-8")

    logger.info("Saved imbalance comparison to %s", comparison_path)
    logger.info("Saved best strategy summary to %s", best_strategy_path)
    logger.info("Saved HTML report to %s", html_path)

    print("\n=== Imbalance Pipeline Complete ===")
    print(comparison_df.to_string(index=False))
    print("\nBest Strategy Per Model:")
    print(best_by_model.to_string(index=False))
    print(f"\nReports saved to: {reports_dir}")


if __name__ == "__main__":
    run()