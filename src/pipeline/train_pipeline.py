from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from src.config.settings import (
    ID_COLUMNS,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    TARGET_COLUMN_CANDIDATES,
    ensure_directories,
)
from src.evaluation.cross_validation import (
    evaluate_models_with_cv,
    select_best_model,
)
from src.evaluation.model_factory import build_model_pipelines


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


# =============================================================================
# Columns that must NEVER be used as input features
# =============================================================================

LEAKAGE_COLUMNS = [
    "TWF",  # Tool Wear Failure
    "HDF",  # Heat Dissipation Failure
    "PWF",  # Power Failure
    "OSF",  # Overstrain Failure
    "RNF",  # Random Failure
]


# =============================================================================
# Utility Functions
# =============================================================================


def infer_target_column(df: pd.DataFrame) -> str:
    """
    Infer the target column from configured candidates.
    """

    for candidate in TARGET_COLUMN_CANDIDATES:
        if candidate in df.columns:
            return candidate

    raise KeyError(
        f"Could not infer target column. Tried: {TARGET_COLUMN_CANDIDATES}"
    )


def prepare_dataset(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Prepare training dataset.
    """

    target_column = infer_target_column(df)

    drop_columns = []

    drop_columns.append(target_column)
    drop_columns.extend(ID_COLUMNS)
    drop_columns.extend(LEAKAGE_COLUMNS)

    drop_columns = [
        column
        for column in drop_columns
        if column in df.columns
    ]

    logger.info(
        "Dropping %d columns: %s",
        len(drop_columns),
        drop_columns,
    )

    X = df.drop(
        columns=drop_columns,
        errors="ignore",
    )

    y = df[target_column].astype(int)

    if X.empty:
        raise ValueError(
            "Feature dataframe is empty after preprocessing."
        )

    logger.info(
        "Final feature count: %d",
        X.shape[1],
    )

    logger.info(
        "Feature columns:\n%s",
        list(X.columns),
    )

    return X, y


def save_model(
    model: Pipeline,
    output_path: Path,
) -> None:
    """
    Save trained model.
    """

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        model,
        output_path,
    )

    logger.info(
        "Saved model to %s",
        output_path,
    )


def save_feature_columns(
    X: pd.DataFrame,
) -> None:
    """
    Save feature ordering.
    """

    feature_path = MODELS_DIR / "feature_columns.pkl"

    joblib.dump(
        list(X.columns),
        feature_path,
    )

    logger.info(
        "Saved feature columns to %s",
        feature_path,
    )


# =============================================================================
# Training Result
# =============================================================================


@dataclass(slots=True)
class TrainingResult:
    """
    Training pipeline outputs.
    """

    model_name: str
    model: Pipeline
    model_path: Path
    feature_columns: list[str]
    summary_df: pd.DataFrame
    fold_df: pd.DataFrame
    reports_dir: Path


# =============================================================================
# Training Pipeline
# =============================================================================


def run() -> TrainingResult:
    """
    Execute the complete training pipeline.
    """

    ensure_directories()

    dataset_path = (
        PROCESSED_DATA_DIR
        / "processed_ai4i.csv"
    )

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {dataset_path}"
        )

    logger.info(
        "Loading processed dataset..."
    )

    df = pd.read_csv(dataset_path)

    logger.info(
        "Dataset shape: %s",
        df.shape,
    )

    X, y = prepare_dataset(df)

    logger.info(
        "Feature matrix shape: %s",
        X.shape,
    )

    logger.info(
        "Target distribution:\n%s",
        y.value_counts(),
    )

    logger.info(
        "Building model pipelines..."
    )

    models = build_model_pipelines(
        X=X,
        random_state=RANDOM_STATE,
    )

    logger.info(
        "Running cross-validation..."
    )

    summary_df, fold_df, results = (
        evaluate_models_with_cv(
            models=models,
            X=X,
            y=y,
            n_splits=5,
            random_state=RANDOM_STATE,
        )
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

    best_model_name, _ = select_best_model(
        results,
        metric="f1",
    )

    logger.info(
        "Best model selected: %s",
        best_model_name,
    )

    best_model = models[best_model_name]

    logger.info(
        "Training best model on full dataset..."
    )

    best_model.fit(
        X,
        y,
    )

    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_path = (
        MODELS_DIR
        / "best_model.pkl"
    )

    save_model(
        best_model,
        model_path,
    )

    save_feature_columns(
        X,
    )

    reports_dir = Path("reports")

    reports_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_df.to_csv(
        reports_dir / "training_model_metrics.csv",
        index=False,
    )

    fold_df.to_csv(
        reports_dir / "training_cross_validation.csv",
        index=False,
    )

    logger.info("=" * 80)
    logger.info(
        "Training pipeline completed successfully."
    )
    logger.info(
        "Best Model : %s",
        best_model_name,
    )
    logger.info(
        "Model Path : %s",
        model_path,
    )
    logger.info(
        "Feature Count : %d",
        X.shape[1],
    )
    logger.info("=" * 80)

    print("\n==============================")
    print("Training Pipeline Complete")
    print("==============================")
    print(summary_df.to_string(index=False))
    print(f"\nBest Model     : {best_model_name}")
    print(f"Saved Model    : {model_path}")
    print(f"Feature Count  : {X.shape[1]}")
    print(f"Reports Folder : {reports_dir}")

    return TrainingResult(
        model_name=best_model_name,
        model=best_model,
        model_path=model_path,
        feature_columns=list(X.columns),
        summary_df=summary_df,
        fold_df=fold_df,
        reports_dir=reports_dir,
    )


if __name__ == "__main__":
    run()