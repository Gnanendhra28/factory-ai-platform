# src/pipeline/train_pipeline.py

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
    Infer the target column from the configured candidate names.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe.

    Returns
    -------
    str
        Target column name.

    Raises
    ------
    KeyError
        If no valid target column exists.
    """

    for candidate in TARGET_COLUMN_CANDIDATES:
        if candidate in df.columns:
            return candidate

    raise KeyError(
        f"Could not infer target column. "
        f"Tried: {TARGET_COLUMN_CANDIDATES}"
    )


def prepare_dataset(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Prepare features and target for model training.

    Drops:
    - Target column
    - ID columns
    - Failure-type leakage columns

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    Tuple[pd.DataFrame, pd.Series]
    """

    target_column = infer_target_column(df)

    drop_columns = []

    drop_columns.append(target_column)

    drop_columns.extend(ID_COLUMNS)

    drop_columns.extend(LEAKAGE_COLUMNS)

    drop_columns = [
        col
        for col in drop_columns
        if col in df.columns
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
    model,
    output_path: Path,
) -> None:
    """
    Save trained model.

    Parameters
    ----------
    model
        Trained sklearn pipeline.

    output_path : Path
        Destination path.
    """

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        model,
        output_path,
    )


def save_feature_columns(
    X: pd.DataFrame,
) -> None:
    """
    Save feature column ordering for inference.

    Parameters
    ----------
    X : pd.DataFrame
        Training feature matrix.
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
# Training Pipeline
# =============================================================================

def run() -> None:
    """
    Execute the complete training pipeline.

    Steps
    -----
    1. Load processed dataset
    2. Prepare features
    3. Build candidate models
    4. Evaluate via cross-validation
    5. Select best model
    6. Train on full dataset
    7. Save trained model
    8. Save feature ordering
    9. Save evaluation reports
    """

    ensure_directories()

    dataset_path = (
        PROCESSED_DATA_DIR /
        "processed_ai4i.csv"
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
        MODELS_DIR /
        "best_model.pkl"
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
        reports_dir /
        "training_model_metrics.csv",
        index=False,
    )

    fold_df.to_csv(
        reports_dir /
        "training_cross_validation.csv",
        index=False,
    )

    logger.info(
        "=" * 80
    )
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
    logger.info(
        "=" * 80
    )

    print("\n==============================")
    print("Training Pipeline Complete")
    print("==============================")
    print(summary_df.to_string(index=False))
    print(f"\nBest Model     : {best_model_name}")
    print(f"Saved Model    : {model_path}")
    print(f"Feature Count  : {X.shape[1]}")
    print(f"Reports Folder : {reports_dir}")


if __name__ == "__main__":
    run()