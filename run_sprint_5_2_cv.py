# run_sprint_5_2_cv.py
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from sklearn.base import clone

from src.config.settings import (
    ID_COLUMNS,
    N_SPLITS,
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
    for candidate in TARGET_COLUMN_CANDIDATES:
        if candidate in df.columns:
            return candidate
    raise KeyError(f"Could not infer target column. Tried: {TARGET_COLUMN_CANDIDATES}")


def prepare_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    target_column = infer_target_column(df)

    drop_columns = [c for c in ID_COLUMNS if c in df.columns]
    feature_df = df.drop(columns=[target_column] + drop_columns, errors="ignore")
    target = df[target_column].astype(int)

    if feature_df.empty:
        raise ValueError("Feature dataframe is empty after dropping target/id columns.")

    return feature_df, target


def main() -> None:
    ensure_directories()

    dataset_path = PROCESSED_DATA_DIR / "processed_ai4i.csv"
    if not dataset_path.exists():
        raise FileNotFoundError(f"Processed dataset not found at: {dataset_path}")

    logger.info("Loading processed dataset from %s", dataset_path)
    df = pd.read_csv(dataset_path)
    logger.info("Dataset shape: %s", df.shape)

    X, y = prepare_dataset(df)
    logger.info(
        "Feature shape: %s | Target distribution: %s",
        X.shape,
        y.value_counts().to_dict(),
    )

    logger.info("Building model pipelines")
    models = build_model_pipelines(X, random_state=RANDOM_STATE)

    logger.info("Running %d-fold Stratified Cross-Validation", N_SPLITS)
    summary_df, fold_df, results = evaluate_models_with_cv(
        models=models,
        X=X,
        y=y,
        n_splits=N_SPLITS,
        random_state=RANDOM_STATE,
    )

    best_model_name = select_best_model(summary_df)
    logger.info("Best model selected: %s", best_model_name)

    reports_dir = REPORTS_DIR
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Save tabular reports
    summary_df_sorted = summary_df.sort_values(
        by=[
            "mean_f1",
            "mean_roc_auc",
            "mean_recall",
            "mean_precision",
            "mean_accuracy",
        ],
        ascending=False,
    )
    summary_df_sorted.to_csv(reports_dir / "model_metrics.csv", index=False)
    fold_df.to_csv(reports_dir / "cross_validation.csv", index=False)

    # Fit the best model on the full dataset for artifact generation
    best_estimator = clone(models[best_model_name])
    best_estimator.fit(X, y)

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

    feature_importance_path = reports_dir / "feature_importance.png"
    generated_feature_importance = save_feature_importance_plot(
        fitted_model=best_estimator,
        output_path=feature_importance_path,
        top_n=20,
        title=f"Feature Importance - {best_model_name}",
    )

    report_path = generate_training_report(
        summary_df=summary_df_sorted,
        fold_df=fold_df,
        best_model_name=best_model_name,
        reports_dir=reports_dir,
        feature_importance_path=(
            feature_importance_path if generated_feature_importance else None
        ),
    )

    logger.info("Saved model_metrics.csv")
    logger.info("Saved cross_validation.csv")
    logger.info("Saved confusion_matrix.png")
    logger.info("Saved roc_curve.png")
    logger.info("Saved precision_recall_curve.png")
    if generated_feature_importance:
        logger.info("Saved feature_importance.png")
    logger.info("Saved training_report.html at %s", report_path)

    print("\n=== Sprint 5.2 Step 1 Complete ===")
    print(summary_df_sorted.to_string(index=False))
    print(f"\nBest Model: {best_model_name}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
