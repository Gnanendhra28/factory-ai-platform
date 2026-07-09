# src/pipeline/train_pipeline.py

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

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
)

from src.evaluation.model_factory import (
    build_model_pipelines,
)

from src.tuning.optuna_pipeline import (
    OptunaPipeline,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


# ==========================================================
# Dataset Helpers
# ==========================================================

def infer_target_column(
    dataframe: pd.DataFrame,
) -> str:
    """
    Infer the target column.

    Raises
    ------
    KeyError
        If no supported target column exists.
    """

    for candidate in TARGET_COLUMN_CANDIDATES:

        if candidate in dataframe.columns:

            return candidate

    raise KeyError(

        "Unable to infer target column. "

        f"Candidates: {TARGET_COLUMN_CANDIDATES}"

    )


def prepare_dataset(
    dataframe: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Split dataframe into X and y.
    """

    target_column = infer_target_column(
        dataframe,
    )

    drop_columns = [

        column

        for column in ID_COLUMNS

        if column in dataframe.columns

    ]

    X = dataframe.drop(

        columns=[target_column] + drop_columns,

        errors="ignore",

    )

    y = dataframe[target_column].astype(
        int,
    )

    if X.empty:

        raise ValueError(
            "Feature dataframe is empty."
        )

    return X, y


# ==========================================================
# Model Utilities
# ==========================================================

def save_model(
    model: Any,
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


# ==========================================================
# Training Pipeline
# ==========================================================

def run(
    enable_tuning: bool = True,
    n_trials: int = 50,
) -> None:
    """
    Enterprise Training Pipeline.

    Steps
    -----

    1. Load processed dataset

    2. Prepare dataset

    3. Build preprocessing pipelines

    4. Evaluate all models

    5. Select best model

    6. Train best model

    7. Save baseline model

    8. Optional Optuna tuning

    9. Save reports
    """

    ensure_directories()

    dataset_path = (
        PROCESSED_DATA_DIR
        / "processed_ai4i.csv"
    )

    if not dataset_path.exists():

        raise FileNotFoundError(

            f"{dataset_path} not found."

        )

    logger.info(
        "=" * 70
    )

    logger.info(
        "SMARTFACTORY AI TRAINING PIPELINE"
    )

    logger.info(
        "=" * 70
    )

    logger.info(
        "Loading processed dataset..."
    )

    dataframe = pd.read_csv(
        dataset_path,
    )

    logger.info(
        "Dataset Shape : %s",
        dataframe.shape,
    )

    X, y = prepare_dataset(
        dataframe,
    )

    logger.info(
        "Feature Shape : %s",
        X.shape,
    )

    logger.info(
        "Target Distribution : %s",
        y.value_counts().to_dict(),
    )

    logger.info(
        "Building model pipelines..."
    )

    models = build_model_pipelines(

        X,

        random_state=RANDOM_STATE,

    )

    logger.info(
        "Running enterprise cross validation..."
    )

    summary_df, fold_df, evaluation_results = (

        evaluate_models_with_cv(

            models=models,

            X=X,

            y=y,

            n_splits=5,

            random_state=RANDOM_STATE,

        )

    )
        # --------------------------------------------------
    # Model Ranking
    # --------------------------------------------------

    summary_df = summary_df.sort_values(
        by=[
            "mean_f1",
            "mean_roc_auc",
            "mean_recall",
            "mean_precision",
            "mean_accuracy",
        ],
        ascending=False,
    ).reset_index(
        drop=True,
    )

    logger.info(
        "Model ranking completed."
    )

    # --------------------------------------------------
    # Best Baseline Model
    # --------------------------------------------------

    best_model_name = summary_df.iloc[0][
        "model"
    ]

    logger.info(
        "Best baseline model: %s",
        best_model_name,
    )

    best_pipeline = models[
        best_model_name
    ]

    logger.info(
        "Training best baseline model on full dataset..."
    )

    best_pipeline.fit(
        X,
        y,
    )

    baseline_model_path = (
        MODELS_DIR
        / "best_model.pkl"
    )

    save_model(
        best_pipeline,
        baseline_model_path,
    )

    logger.info(
        "Baseline model saved to %s",
        baseline_model_path,
    )

    # --------------------------------------------------
    # Sprint 5.3
    # Hyperparameter Optimization
    # --------------------------------------------------

    tuning_results = None

    if enable_tuning:

        logger.info(
            "=" * 70
        )

        logger.info(
            "STARTING OPTUNA HYPERPARAMETER OPTIMIZATION"
        )

        logger.info(
            "=" * 70
        )

        try:

            tuning_pipeline = OptunaPipeline(

                model_name=best_model_name,

                pipeline=best_pipeline,

                X=X,

                y=y,

            )

            tuning_results = tuning_pipeline.run(

                n_trials=n_trials,

            )

            logger.info(
                "Optuna optimization completed."
            )

            logger.info(
                "Best Optimization Score : %.6f",
                tuning_results[
                    "best_score"
                ],
            )

            logger.info(
                "Optimized model saved to %s",
                tuning_results[
                    "model_path"
                ],
            )

            logger.info(
                "Reports saved to %s",
                tuning_results[
                    "report_directory"
                ],
            )

        except Exception:

            logger.exception(

                "Hyperparameter optimization failed."

            )

            logger.warning(

                "Continuing with baseline model."

            )

    else:

        logger.info(

            "Hyperparameter optimization skipped."

        )
            # --------------------------------------------------
    # Save Reports
    # --------------------------------------------------

    reports_dir = Path("reports")

    reports_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_output = (
        reports_dir /
        "training_model_metrics.csv"
    )

    fold_output = (
        reports_dir /
        "training_cross_validation.csv"
    )

    summary_df.to_csv(
        summary_output,
        index=False,
    )

    fold_df.to_csv(
        fold_output,
        index=False,
    )

    logger.info(
        "Training reports saved."
    )

    # --------------------------------------------------
    # Training Summary
    # --------------------------------------------------

    print()

    print("=" * 70)

    print(
        "TRAINING PIPELINE COMPLETED"
    )

    print("=" * 70)

    print()

    print(
        "Cross Validation Summary"
    )

    print("-" * 70)

    print(
        summary_df.to_string(
            index=False,
        )
    )

    print()

    print(
        f"Best Baseline Model : {best_model_name}"
    )

    print(
        f"Baseline Model Path : {baseline_model_path}"
    )

    print()

    if tuning_results is not None:

        print("=" * 70)

        print(
            "OPTUNA OPTIMIZATION SUMMARY"
        )

        print("=" * 70)

        print()

        print(
            f"Best Optimization Score : "
            f"{tuning_results['best_score']:.6f}"
        )

        print()

        print(
            "Best Hyperparameters"
        )

        print("-" * 70)

        for parameter, value in sorted(

            tuning_results[
                "best_parameters"
            ].items()

        ):

            print(
                f"{parameter:<30} : {value}"
            )

        print()

        print(
            f"Optimized Model Path : "
            f"{tuning_results['model_path']}"
        )

        print()

        print(
            f"Optuna Reports : "
            f"{tuning_results['report_directory']}"
        )

    else:

        print()

        print(
            "Optuna tuning was skipped "
            "or terminated."
        )

    print()

    print("=" * 70)

    logger.info(
        "Enterprise training pipeline completed successfully."
    )


if __name__ == "__main__":

    run(
        enable_tuning=True,
        n_trials=50,
    )