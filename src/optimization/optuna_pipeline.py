"""
Enterprise Optuna Optimization Pipeline.

This module orchestrates the complete hyperparameter optimization workflow
for the SmartFactory AI Platform.

Workflow
--------
1. Load processed dataset
2. Prepare features
3. Build candidate model pipelines
4. Optimize every model using Optuna
5. Retrain optimized models
6. Evaluate optimized models
7. Select best optimized model
8. Generate optimization reports
9. Export Optuna studies
10. Persist best optimized model

The implementation intentionally reuses existing project components and
does not duplicate training or evaluation logic.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.base import ClassifierMixin

from src.config.settings import (
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
)

from src.evaluation.cross_validation import (
    evaluate_models_with_cv,
)

from src.evaluation.model_factory import (
    build_model_pipelines,
)

from src.optimization.reports import (
    OptimizationReportGenerator,
)

from src.optimization.tuner import (
    OptunaTuner,
)

from src.optimization.utils import (
    export_study,
)

from src.pipeline.train_pipeline import (
    prepare_dataset,
)

logger = logging.getLogger(__name__)


# ======================================================================#
# Dataclasses
# ======================================================================#


@dataclass(slots=True)
class OptimizationResult:
    """
    Stores the complete optimization outcome.
    """

    best_model_name: str
    best_model: ClassifierMixin
    best_score: float
    optimized_models: dict[str, ClassifierMixin]
    studies: dict[str, Any]
    evaluation_results: pd.DataFrame
    report_directory: Path
    model_path: Path


# ======================================================================#
# Pipeline
# ======================================================================#


class OptunaPipeline:
    """
    Enterprise Optuna optimization pipeline.

    This class coordinates all optimization stages while reusing existing
    project modules.
    """

    def __init__(
        self,
        dataset_path: Path | None = None,
        reports_dir: Path | None = None,
        models_dir: Path | None = None,
    ) -> None:
        """
        Initialize pipeline.

        Parameters
        ----------
        dataset_path:
            Processed dataset path.

        reports_dir:
            Directory for optimization reports.

        models_dir:
            Directory for optimized models.
        """

        self.dataset_path = (
            dataset_path
            if dataset_path is not None
            else PROCESSED_DATA_DIR / "processed_ai4i.csv"
        )

        self.reports_dir = (
            reports_dir
            if reports_dir is not None
            else Path("reports") / "optimization"
        )

        self.models_dir = (
            models_dir
            if models_dir is not None
            else MODELS_DIR
        )

        self.reports_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.models_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.dataset: pd.DataFrame | None = None

        self.X_train = None
        self.y_train = None

        self.models: dict[str, Any] = {}

        self.optimized_models: dict[str, Any] = {}

        self.studies: dict[str, Any] = {}

        self.best_params: dict[str, dict[str, Any]] = {}

        self.evaluation_results: pd.DataFrame | None = None

        self.best_model_name: str | None = None
        self.best_model: ClassifierMixin | None = None
        self.best_score: float = float("-inf")

        logger.info(
            "OptunaPipeline initialized successfully."
        )

    # ------------------------------------------------------------------#
    # Dataset
    # ------------------------------------------------------------------#

    def load_dataset(self) -> pd.DataFrame:
        """
        Load processed dataset.

        Returns
        -------
        pd.DataFrame
            Loaded dataframe.
        """

        logger.info(
            "Loading processed dataset from %s",
            self.dataset_path,
        )

        if not self.dataset_path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {self.dataset_path}"
            )

        self.dataset = pd.read_csv(
            self.dataset_path,
        )

        logger.info(
            "Dataset loaded successfully."
        )

        logger.info(
            "Dataset shape: %s",
            self.dataset.shape,
        )

        return self.dataset

    # ------------------------------------------------------------------#
    # Feature preparation
    # ------------------------------------------------------------------#

    def prepare_features(self) -> None:
        """
        Prepare train/test datasets.

        Uses the existing prepare_dataset implementation from the
        training pipeline.
        """

        logger.info(
            "Preparing training features..."
        )

        if self.dataset is None:
            raise RuntimeError(
                "Dataset must be loaded before feature preparation."
            )

        self.X_train, self.y_train = prepare_dataset( 
            self.dataset,
        ) 
        logger.info(    
            "Training shape: %s",   
            self.X_train.shape,
        )     

        logger.info(
            "Training features prepared successfully."
        )

        logger.info(
            "Training shape: %s",
            self.X_train.shape,
        )

        

    # ------------------------------------------------------------------#
    # Models
    # ------------------------------------------------------------------#

    def build_models(self) -> None:
        """
        Build candidate model pipelines.

        Reuses model_factory.py.
        """

        logger.info(
            "Building candidate model pipelines..."
        )

        self.models = build_model_pipelines(
            X=self.X_train,
            random_state=RANDOM_STATE,
        )

        logger.info(
            "Built %d candidate models.",
            len(self.models),
        )

        logger.info(
            "Candidate models: %s",
            ", ".join(self.models.keys()),
        )

    # ------------------------------------------------------------------#
    # Optimization
    # ------------------------------------------------------------------#

    def optimize_models(self) -> None:
        """
        Optimize every candidate model using Optuna.
        """

        logger.info(
            "=" * 70
        )
        logger.info(
            "Starting Optuna optimization..."
        )
        logger.info(
            "=" * 70
        )

        if not self.models:
            raise RuntimeError(
                "Models have not been created."
            )

        for model_name, pipeline in self.models.items():

            logger.info(
                "Optimizing model: %s",
                model_name,
            )

            tuner = OptunaTuner(
                X=self.X_train,
                y=self.y_train,
                model_name=model_name,
            )

            study = tuner.optimize(
                n_trials=50,
            )

            self.studies[model_name] = study

            self.best_params[model_name] = (
                study.best_params
            )

            logger.info(
                "Optimization finished for %s",
                model_name,
            )

            logger.info(
                "Best CV Score: %.6f",
                study.best_value,
            )

            logger.info(
                "Best Parameters: %s",
                study.best_params,
            )
    # ------------------------------------------------------------------#
    # Retraining
    # ------------------------------------------------------------------#

    def retrain_models(self) -> None:
        """
        Retrain all candidate models using the optimal
        hyperparameters discovered by Optuna.
        """

        logger.info("=" * 70)
        logger.info("Retraining optimized models...")
        logger.info("=" * 70)

        if not self.best_params:
            raise RuntimeError(
                "No optimization results found. "
                "Run optimize_models() first."
            )

        self.optimized_models.clear()

        for model_name, pipeline in self.models.items():

            logger.info(
                "Retraining optimized %s...",
                model_name,
            )

            params = self.best_params.get(
                model_name,
                {},
            )

            if params:
                pipeline_params = {
                    f"model__{key}": value
                    for key, value in params.items()
                }
                pipeline.set_params(**pipeline_params)

            pipeline.fit(
                self.X_train,
                self.y_train,
            )

            self.optimized_models[
                model_name
            ] = pipeline

            logger.info(
                "%s retrained successfully.",
                model_name,
            )

        logger.info(
            "Successfully retrained %d optimized models.",
            len(self.optimized_models),
        )

    # ------------------------------------------------------------------#
    # Evaluation
    # ------------------------------------------------------------------#

    def evaluate_models(self) -> pd.DataFrame:
        """
        Evaluate optimized models using the existing
        cross-validation engine.

        Returns
        -------
        pd.DataFrame
            Cross-validation summary.
        """

        logger.info("=" * 70)
        logger.info("Evaluating optimized models...")
        logger.info("=" * 70)

        if not self.optimized_models:
            raise RuntimeError(
                "Optimized models are unavailable."
            )

        evaluation_output = evaluate_models_with_cv(
            models=self.optimized_models,
            X=self.X_train,
            y=self.y_train,
        )

        if isinstance(
            evaluation_output,
            tuple,
        ):
            self.evaluation_results = (
                evaluation_output[0]
            )
        else:
            self.evaluation_results = (
                evaluation_output
            )

        logger.info(
            "Optimized model evaluation completed."
        )

        return self.evaluation_results

    # ------------------------------------------------------------------#
    # Best Model Selection
    # ------------------------------------------------------------------#

    def select_best_model(self) -> None:
        """
        Select the highest-performing optimized model.
        """

        logger.info("=" * 70)
        logger.info("Selecting best optimized model...")
        logger.info("=" * 70)

        if self.evaluation_results is None:
            raise RuntimeError(
                "Evaluation results not available."
            )
        print(self.evaluation_results.columns.tolist())
        score_column = "mean_f1"

        if score_column not in self.evaluation_results.columns:
            raise RuntimeError(
                f"Column '{score_column}' not found in evaluation results."
           )

        model_column = "model"

        if model_column not in self.evaluation_results.columns:
            raise RuntimeError(
                f"column '{model_column}' not found in evaluation results."
            )

        best_row = (
            self.evaluation_results
            .sort_values(
                by=score_column,
                ascending=False,
            )
            .iloc[0]
        )

        self.best_model_name = best_row[model_column]

        self.best_score = float(
            best_row[score_column]
        )

        self.best_model = self.optimized_models[
            self.best_model_name
        ]

        logger.info(
            "Best optimized model: %s",
            self.best_model_name,
        )

        logger.info(
            "Best score (%s): %.6f",
            score_column,
            self.best_score,
        )

    # ------------------------------------------------------------------#
    # Reports
    # ------------------------------------------------------------------#
    def generate_reports(
        self,
    ) -> None:
        """
        Generate Optuna reports for every optimized model.
        """

        logger.info("=" * 70)
        logger.info("Generating optimization reports...")
        logger.info("=" * 70)

        self.report_paths = {}

        for model_name, study in self.studies.items():

            logger.info(
                "Generating reports for %s...",
                model_name,
            )

            model_report_dir = (
                self.reports_dir
                / model_name
            )

            model_report_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            report_generator = OptimizationReportGenerator(
                study=study,
                output_dir=model_report_dir,
            )

            report_files = report_generator.generate_all()

            self.report_paths[model_name] = report_files

            logger.info(
                "Completed reports for %s",
                model_name,
            )

        logger.info("=" * 70)
        logger.info("Optimization report generation completed.")
        logger.info("=" * 70)

    # ------------------------------------------------------------------#
    # Persistence
    # ------------------------------------------------------------------#

    def save_best_model(self) -> Path:
        """
        Save the best optimized model.

        Returns
        -------
        Path
            Saved model path.
        """

        logger.info("=" * 70)
        logger.info("Saving best optimized model...")
        logger.info("=" * 70)

        if self.best_model is None:
            raise RuntimeError(
                "Best model has not been selected."
            )

        model_path = (
            self.models_dir
            / "best_optimized_model.joblib"
        )

        joblib.dump(
            self.best_model,
            model_path,
        )

        logger.info(
            "Best optimized model saved to %s",
            model_path,
        )

        return model_path
            # ------------------------------------------------------------------#
    # Pipeline Runner
    # ------------------------------------------------------------------#

    def run(self) -> OptimizationResult:
        """
        Execute the complete Optuna optimization pipeline.

        Returns
        -------
        OptimizationResult
            Final optimization artifacts.
        """

        logger.info("=" * 70)
        logger.info("Starting Enterprise Optuna Optimization Pipeline")
        logger.info("=" * 70)

        self.load_dataset()

        self.prepare_features()

        self.build_models()

        self.optimize_models()

        self.retrain_models()

        self.evaluate_models()

        self.select_best_model()

        self.generate_reports()

        model_path = self.save_best_model()

        logger.info("=" * 70)
        logger.info("Optimization Pipeline Completed Successfully")
        logger.info("=" * 70)

        logger.info(
            "Best Optimized Model : %s",
            self.best_model_name,
        )

        logger.info(
            "Best Score : %.6f",
            self.best_score,
        )

        logger.info(
            "Saved Model : %s",
            model_path,
        )

        return OptimizationResult(
            best_model_name=self.best_model_name,
            best_model=self.best_model,
            best_score=self.best_score,
            optimized_models=self.optimized_models,
            studies=self.studies,
            evaluation_results=self.evaluation_results,
            report_directory=self.reports_dir,
            model_path=model_path,
        )

# ======================================================================#
# Main
# ======================================================================#

def main() -> None:
    """
    Execute the Optuna optimization pipeline.
    """

    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s | "
            "%(levelname)s | "
            "%(name)s | "
            "%(message)s"
        ),
    )

    pipeline = OptunaPipeline()

    result = pipeline.run()

    logger.info("=" * 70)
    logger.info("Optimization Summary")
    logger.info("=" * 70)

    logger.info(
        "Best Model : %s",
        result.best_model_name,
    )

    logger.info(
        "Best Score : %.6f",
        result.best_score,
    )

    logger.info(
        "Reports Directory : %s",
        result.report_directory,
    )

    logger.info(
        "Model Path : %s",
        result.model_path,
    )


if __name__ == "__main__":
    main()