"""
Enterprise MLflow Orchestration Pipeline.

This module orchestrates the complete ML lifecycle for the
SmartFactory AI Platform.

Workflow
--------
1. Training Pipeline
2. Optuna Optimization
3. Explainability Pipeline
4. MLflow Experiment Tracking
5. Metrics Logging
6. Artifact Logging
7. Model Registration
8. Report Generation

This module intentionally contains orchestration logic only.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.config.settings import (
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
)

from src.pipeline.train_pipeline import (
    prepare_dataset,
    run as run_training_pipeline,
)

from src.optimization.optuna_pipeline import (
    OptunaPipeline,
    OptimizationResult,
)

from src.explainability.xai_pipeline import (
    ExplainabilityPipeline,
)

from .artifact_logger import ArtifactLogger
from .experiment_tracker import ExperimentTracker
from .metrics_logger import MetricsLogger
from .mlflow_manager import MLflowManager
from .model_registry import ModelRegistry
from .reports import TrackingReport


logger = logging.getLogger(__name__)


# =============================================================================
# Result Dataclass
# =============================================================================


@dataclass(slots=True)
class MLflowPipelineResult:
    """
    Stores outputs from the enterprise MLflow pipeline.
    """

    training_result: Any

    optimization_result: OptimizationResult

    explainability_result: dict[str, Any]

    experiment_id: str

    run_id: str

    registered_model: Any | None

    report_directory: Path


# =============================================================================
# MLflow Pipeline
# =============================================================================


class MLflowPipeline:
    """
    Enterprise MLflow orchestration pipeline.

    Responsibilities
    ----------------
    - Execute training pipeline
    - Execute Optuna optimization
    - Execute explainability pipeline
    - Track experiment with MLflow
    - Log metrics
    - Log parameters
    - Log artifacts
    - Register best model
    - Generate tracking reports
    """

    def __init__(
        self,
        experiment_name: str = "SmartFactory AI Platform",
    ) -> None:
        """
        Initialize pipeline.
        """

        logger.info(
            "Initializing Enterprise MLflow Pipeline..."
        )

        self.experiment_name = experiment_name

        self.manager = MLflowManager(
            experiment_name=experiment_name,
        )

        self.tracker = ExperimentTracker()

        self.metrics_logger = MetricsLogger()

        self.artifact_logger = ArtifactLogger()

        self.registry = ModelRegistry(
            client=self.manager.get_client(),
        )

        self.report_generator = TrackingReport(
            client=self.manager.get_client(),
        )

        self.training_result = None

        self.optimization_result = None

        self.explainability_result = None

    # ------------------------------------------------------------------
    # Dataset
    # ------------------------------------------------------------------

    def _load_features(
        self,
    ) -> tuple[pd.DataFrame, pd.Series]:
        """
        Load processed dataset and prepare features.
        """

        dataset_path = (
            PROCESSED_DATA_DIR
            / "processed_ai4i.csv"
        )

        logger.info(
            "Loading processed dataset from %s",
            dataset_path,
        )

        dataframe = pd.read_csv(
            dataset_path,
        )

        X, y = prepare_dataset(
            dataframe,
        )

        return X, y

    # ------------------------------------------------------------------
    # Parameter Logging
    # ------------------------------------------------------------------

    def _log_training_parameters(
        self,
    ) -> None:
        """
        Log enterprise pipeline parameters.
        """

        self.metrics_logger.log_parameters(
            {
                "project": "SmartFactory AI Platform",
                "framework": "Scikit-Learn",
                "tracking": "MLflow",
                "optimization": "Optuna",
                "explainability": "SHAP",
            }
        )

    # ------------------------------------------------------------------
    # Metrics Logging
    # ------------------------------------------------------------------

    def _log_training_metrics(
        self,
    ) -> None:
        """
        Log best model metrics.
        """

        summary = (
            self.training_result
            .summary_df
            .iloc[0]
        )

        metrics = {}

        for column in summary.index:

            value = summary[column]

            if isinstance(
                value,
                (int, float),
            ):
                metrics[
                    column.lower().replace(
                        " ",
                        "_",
                    )
                ] = float(value)

        self.metrics_logger.log_metrics(
            metrics,
        )

    # ------------------------------------------------------------------
    # Artifact Logging
    # ------------------------------------------------------------------

    def _log_artifacts(
        self,
    ) -> None:
        """
        Upload reports and model artifacts.
        """

        logger.info(
            "Logging MLflow artifacts..."
        )

        self.artifact_logger.log_directory(
            self.training_result.reports_dir,
            artifact_path="training_reports",
        )

        self.artifact_logger.log_directory(
            self.optimization_result.report_directory,
            artifact_path="optimization_reports",
        )

        self.artifact_logger.log_directory(
            self.explainability_result[
                "report_directory"
            ],
            artifact_path="explainability_reports",
        )

        self.artifact_logger.log_file(
            self.training_result.model_path,
            artifact_path="models",
        )

        feature_file = (
            MODELS_DIR
            / "feature_columns.pkl"
        )

        if feature_file.exists():

            self.artifact_logger.log_file(
                feature_file,
                artifact_path="models",
            )
    # ------------------------------------------------------------------
    # Model Registration
    # ------------------------------------------------------------------

    def _register_best_model(
        self,
    ) -> Any | None:
        """
        Register the best trained model with MLflow.
        """

        logger.info(
            "Registering best model..."
        )

        model_name = (
            "SmartFactoryAIModel"
        )

        try:

            self.registry.create_registered_model(
                model_name=model_name,
                description=(
                    "Enterprise predictive maintenance model "
                    "for SmartFactory AI Platform."
                ),
            )

            model_uri = (
                f"runs:/{self.tracker.get_run_id()}/model"
            )

            version = (
                self.registry.register_model(
                    model_uri=model_uri,
                    model_name=model_name,
                    description=(
                        "Automatically registered from "
                        "Enterprise MLflow Pipeline."
                    ),
                )
            )

            logger.info(
                "Model registered successfully."
            )

            return version

        except Exception:

            logger.exception(
                "Model registration failed."
            )

            return None

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def _generate_reports(
        self,
    ) -> Path:
        """
        Generate MLflow experiment reports.

        Returns
        -------
        Path
            Report directory.
        """

        logger.info(
            "Generating MLflow reports..."
        )

        report_dir = (
            REPORTS_DIR
            / "mlflow"
        )

        report_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.report_generator.generate_report(
            experiment_id=self.manager.get_experiment_id(),
            output_directory=report_dir,
        )

        return report_dir

    # ------------------------------------------------------------------
    # Training Stage
    # ------------------------------------------------------------------

    def _run_training(
        self,
    ) -> None:
        """
        Execute enterprise training pipeline.
        """

        logger.info("=" * 80)
        logger.info(
            "Running Training Pipeline"
        )
        logger.info("=" * 80)

        start = time.perf_counter()

        self.training_result = (
            run_training_pipeline()
        )

        execution_time = (
            time.perf_counter()
            - start
        )

        self.metrics_logger.log_execution_time(
            stage="training",
            execution_time=execution_time,
        )

    # ------------------------------------------------------------------
    # Optimization Stage
    # ------------------------------------------------------------------

    def _run_optimization(
        self,
    ) -> None:
        """
        Execute Optuna optimization.
        """

        logger.info("=" * 80)
        logger.info(
            "Running Optuna Pipeline"
        )
        logger.info("=" * 80)

        start = time.perf_counter()

        pipeline = OptunaPipeline()

        self.optimization_result = (
            pipeline.run()
        )

        execution_time = (
            time.perf_counter()
            - start
        )

        self.metrics_logger.log_execution_time(
            stage="optimization",
            execution_time=execution_time,
        )

        self.metrics_logger.log_optuna_metrics(
            best_score=self.optimization_result.best_score,
            number_of_trials=sum(
                len(study.trials)
                for study in self.optimization_result.studies.values()
            ),
        )

    # ------------------------------------------------------------------
    # Explainability Stage
    # ------------------------------------------------------------------

    def _run_explainability(
        self,
    ) -> None:
        """
        Execute explainability pipeline.
        """

        logger.info("=" * 80)
        logger.info(
            "Running Explainability Pipeline"
        )
        logger.info("=" * 80)

        start = time.perf_counter()

        X, _ = self._load_features()

        pipeline = ExplainabilityPipeline(
            pipeline=self.training_result.model,
            X=X,
        )

        self.explainability_result = (
            pipeline.run()
        )

        execution_time = (
            time.perf_counter()
            - start
        )

        self.metrics_logger.log_execution_time(
            stage="explainability",
            execution_time=execution_time,
        )

        self.metrics_logger.log_shap_metrics(
            number_of_features=len(
                self.training_result.feature_columns
            ),
            number_of_samples=len(X),
        )
            # ------------------------------------------------------------------
    # Pipeline Runner
    # ------------------------------------------------------------------

    def run(
        self,
    ) -> MLflowPipelineResult:
        """
        Execute the complete Enterprise MLflow pipeline.

        Returns
        -------
        MLflowPipelineResult
            Complete pipeline outputs.
        """

        logger.info("=" * 80)
        logger.info(
            "Starting Enterprise MLflow Pipeline"
        )
        logger.info("=" * 80)

        registered_model = None

        with self.tracker.run(
            run_name="Enterprise SmartFactory Pipeline",
        ):

            self.tracker.log_source(
                source="SmartFactory AI Platform",
                pipeline="MLflow Pipeline",
                stage="Production",
            )

            self.tracker.log_environment(
                "development",
            )

            self._log_training_parameters()

            # ----------------------------------------------------------
            # Training
            # ----------------------------------------------------------

            self._run_training()

            # ----------------------------------------------------------
            # Hyperparameter Optimization
            # ----------------------------------------------------------

            self._run_optimization()

            # ----------------------------------------------------------
            # Explainability
            # ----------------------------------------------------------

            self._run_explainability()

            # ----------------------------------------------------------
            # Metrics
            # ----------------------------------------------------------

            self._log_training_metrics()

            # ----------------------------------------------------------
            # Model
            # ----------------------------------------------------------

            self.artifact_logger.log_sklearn_model(
                model=self.training_result.model,
                artifact_path="model",
            )

            # ----------------------------------------------------------
            # Artifacts
            # ----------------------------------------------------------

            self._log_artifacts()

            # ----------------------------------------------------------
            # Registry
            # ----------------------------------------------------------

            registered_model = (
                self._register_best_model()
            )

            # ----------------------------------------------------------
            # Reports
            # ----------------------------------------------------------

            report_directory = (
                self._generate_reports()
            )

            run_id = (
                self.tracker.get_run_id()
                or ""
            )

        logger.info("=" * 80)
        logger.info(
            "Enterprise MLflow Pipeline Completed Successfully."
        )
        logger.info("=" * 80)

        logger.info(
            "Run ID : %s",
            run_id,
        )

        logger.info(
            "Experiment ID : %s",
            self.manager.get_experiment_id(),
        )

        logger.info(
            "Best Model : %s",
            self.training_result.model_name,
        )

        logger.info(
            "Optimization Score : %.6f",
            self.optimization_result.best_score,
        )

        logger.info(
            "Reports : %s",
            report_directory,
        )

        return MLflowPipelineResult(
            training_result=self.training_result,
            optimization_result=self.optimization_result,
            explainability_result=self.explainability_result,
            experiment_id=self.manager.get_experiment_id(),
            run_id=run_id,
            registered_model=registered_model,
            report_directory=report_directory,
        )


# =============================================================================
# Main
# =============================================================================


def main() -> None:
    """
    Execute the Enterprise MLflow pipeline.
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

    pipeline = MLflowPipeline()

    result = pipeline.run()

    logger.info("=" * 80)
    logger.info(
        "MLflow Pipeline Summary"
    )
    logger.info("=" * 80)

    logger.info(
        "Experiment ID : %s",
        result.experiment_id,
    )

    logger.info(
        "Run ID : %s",
        result.run_id,
    )

    logger.info(
        "Training Model : %s",
        result.training_result.model_name,
    )

    logger.info(
        "Optimized Model : %s",
        result.optimization_result.best_model_name,
    )

    logger.info(
        "Optimization Score : %.6f",
        result.optimization_result.best_score,
    )

    logger.info(
        "Reports Directory : %s",
        result.report_directory,
    )


if __name__ == "__main__":
    main()