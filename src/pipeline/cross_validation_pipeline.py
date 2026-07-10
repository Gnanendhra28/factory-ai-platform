# src/pipeline/cross_validation_pipeline.py
from __future__ import annotations

import logging
from pathlib import Path
from typing import Tuple

import joblib
import pandas as pd

from src.config.settings import (
    ID_COLUMNS,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_COLUMN_CANDIDATES,
    ensure_directories,
)
from src.evaluation.cross_validation import evaluate_models_with_cv, select_best_model
from src.evaluation.model_factory import build_model_pipelines
from src.evaluation.reporting import (
    generate_training_report,
    save_confusion_matrix_plot,
    save_feature_importance_plot,
    save_precision_recall_curve_plot,
    save_roc_curve_plot,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def infer_target_column(df: pd.DataFrame) -> str:
    """
    Infer the binary target column from the available dataset columns.
    """
    for candidate in TARGET_COLUMN_CANDIDATES:
        if candidate in df.columns:
            return candidate
    raise KeyError(f"Could not infer target column. Tried: {TARGET_COLUMN_CANDIDATES}")


def prepare_dataset(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Prepare X/y by dropping the target and any identifier columns.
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
    Cross-validation pipeline:
    1. Load processed dataset
    2. Build candidate pipelines
    3. Run 5-fold stratified CV
    4. Save comparison reports
    5. Fit best model on full data for artifact generation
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

    logger.info("Running stratified cross-validation")
    summary_df, fold_df, results = evaluate_models_with_cv(
        models=models,
        X=X,
        y=y,
        n_splits=5,
        random_state=RANDOM_STATE,
    )

    summary_df = summary_df.sort_values(
        by=[
            "mean_f1",
            "mean_roc_auc",
            "mean_recall",
            "mean_precision",
            "mean_accuracy",
        ],
        ascending=False,
    )

    best_model_name = select_best_model(summary_df)
    logger.info("Best model selected: %s", best_model_name)

    reports_dir = REPORTS_DIR
    reports_dir.mkdir(parents=True, exist_ok=True)

    summary_df.to_csv(reports_dir / "model_metrics.csv", index=False)
    fold_df.to_csv(reports_dir / "cross_validation.csv", index=False)

    best_result = results[best_model_name]

    save_confusion_matrix_plot(
        y_true=best_result.oof_true,
        y_pred=best_result.oof_pred,
        output_path=reports_dir / "confusion_matrix.png",
        title=f"Confusion Matrix - {best_model_name}",
    )
    save_roc_curve_plot(
        y_true=best_result.oof_true,
        y_score=best_result.oof_score,
        output_path=reports_dir / "roc_curve.png",
        title=f"ROC Curve - {best_model_name}",
    )
    save_precision_recall_curve_plot(
        y_true=best_result.oof_true,
        y_score=best_result.oof_score,
        output_path=reports_dir / "precision_recall_curve.png",
        title=f"Precision-Recall Curve - {best_model_name}",
    )

    # Fit the best model on full data for feature importance and later reuse.
    best_model = models[best_model_name]
    best_model.fit(X, y)

    feature_importance_path = reports_dir / "feature_importance.png"
    generated_feature_importance = save_feature_importance_plot(
        fitted_model=best_model,
        output_path=feature_importance_path,
        top_n=20,
        title=f"Feature Importance - {best_model_name}",
    )

    report_path = generate_training_report(
        summary_df=summary_df,
        fold_df=fold_df,
        best_model_name=best_model_name,
        reports_dir=reports_dir,
        feature_importance_path=(
            feature_importance_path if generated_feature_importance else None
        ),
    )

    # Save the fitted best model too, so the CV pipeline can directly feed deployment later.
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODELS_DIR / "best_model_cv.pkl")

    logger.info("Saved reports to %s", reports_dir)
    logger.info("Saved training report to %s", report_path)
    logger.info("Saved fitted best model to %s", MODELS_DIR / "best_model_cv.pkl")

    print("\n=== Cross Validation Pipeline Complete ===")
    print(summary_df.to_string(index=False))
    print(f"\nBest Model: {best_model_name}")
    print(f"Training Report: {report_path}")


if __name__ == "__main__":
    run()
