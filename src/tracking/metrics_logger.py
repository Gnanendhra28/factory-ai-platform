"""
Metrics Logger
==============

Enterprise MLflow metrics and parameter logging utilities.

Responsibilities
----------------
- Log model parameters
- Log training metrics
- Log evaluation metrics
- Log cross-validation metrics
- Log Optuna metrics
- Log SHAP metrics
- Log timing information
"""

from __future__ import annotations

import logging
from typing import Any

import mlflow

logger = logging.getLogger(__name__)


class MetricsLogger:
    """
    Enterprise MLflow metrics logger.

    Provides standardized interfaces for logging parameters and
    metrics to MLflow.
    """

    def __init__(self) -> None:
        """Initialize the metrics logger."""
        logger.info("MetricsLogger initialized.")

    # ------------------------------------------------------------------
    # Parameter Logging
    # ------------------------------------------------------------------

    def log_parameter(
        self,
        name: str,
        value: Any,
    ) -> None:
        """
        Log a single parameter.

        Parameters
        ----------
        name : str
            Parameter name.
        value : Any
            Parameter value.
        """
        logger.debug("Logging parameter '%s'.", name)
        mlflow.log_param(name, value)

    def log_parameters(
        self,
        parameters: dict[str, Any],
    ) -> None:
        """
        Log multiple parameters.

        Parameters
        ----------
        parameters : dict[str, Any]
            Dictionary of parameters.
        """
        if not parameters:
            return

        logger.info(
            "Logging %d parameters.",
            len(parameters),
        )

        mlflow.log_params(parameters)

    # ------------------------------------------------------------------
    # Metric Logging
    # ------------------------------------------------------------------

    def log_metric(
        self,
        name: str,
        value: float,
        step: int | None = None,
    ) -> None:
        """
        Log a single metric.

        Parameters
        ----------
        name : str
            Metric name.
        value : float
            Metric value.
        step : int | None
            Optional step.
        """
        logger.debug(
            "Logging metric '%s': %.6f",
            name,
            value,
        )

        mlflow.log_metric(
            key=name,
            value=float(value),
            step=step,
        )

    def log_metrics(
        self,
        metrics: dict[str, float],
        step: int | None = None,
    ) -> None:
        """
        Log multiple metrics.

        Parameters
        ----------
        metrics : dict[str, float]
            Metric dictionary.
        step : int | None
            Optional logging step.
        """
        if not metrics:
            return

        logger.info(
            "Logging %d metrics.",
            len(metrics),
        )

        cleaned_metrics = {
            key: float(value)
            for key, value in metrics.items()
        }

        mlflow.log_metrics(
            cleaned_metrics,
            step=step,
        )

    # ------------------------------------------------------------------
    # Training Metrics
    # ------------------------------------------------------------------

    def log_training_metrics(
        self,
        accuracy: float,
        precision: float,
        recall: float,
        f1_score: float,
        roc_auc: float,
    ) -> None:
        """
        Log model training metrics.

        Parameters
        ----------
        accuracy : float
        precision : float
        recall : float
        f1_score : float
        roc_auc : float
        """
        logger.info("Logging training metrics.")

        self.log_metrics(
            {
                "train_accuracy": accuracy,
                "train_precision": precision,
                "train_recall": recall,
                "train_f1_score": f1_score,
                "train_roc_auc": roc_auc,
            }
        )

    # ------------------------------------------------------------------
    # Evaluation Metrics
    # ------------------------------------------------------------------

    def log_evaluation_metrics(
        self,
        accuracy: float,
        precision: float,
        recall: float,
        f1_score: float,
        roc_auc: float,
    ) -> None:
        """
        Log evaluation metrics.
        """
        logger.info("Logging evaluation metrics.")

        self.log_metrics(
            {
                "test_accuracy": accuracy,
                "test_precision": precision,
                "test_recall": recall,
                "test_f1_score": f1_score,
                "test_roc_auc": roc_auc,
            }
        )

    # ------------------------------------------------------------------
    # Cross Validation
    # ------------------------------------------------------------------

    def log_cross_validation(
        self,
        mean_score: float,
        std_score: float,
    ) -> None:
        """
        Log cross-validation statistics.

        Parameters
        ----------
        mean_score : float
            Mean CV score.
        std_score : float
            Standard deviation.
        """
        logger.info(
            "Logging cross-validation metrics."
        )

        self.log_metrics(
            {
                "cv_mean_score": mean_score,
                "cv_std_score": std_score,
            }
        )

    # ------------------------------------------------------------------
    # Optuna
    # ------------------------------------------------------------------

    def log_optuna_metrics(
        self,
        best_score: float,
        number_of_trials: int,
    ) -> None:
        """
        Log Optuna optimization statistics.

        Parameters
        ----------
        best_score : float
            Best objective value.
        number_of_trials : int
            Completed trials.
        """
        logger.info(
            "Logging Optuna metrics."
        )

        self.log_metric(
            "optuna_best_score",
            best_score,
        )

        self.log_parameter(
            "optuna_trials",
            number_of_trials,
        )

    # ------------------------------------------------------------------
    # SHAP
    # ------------------------------------------------------------------

    def log_shap_metrics(
        self,
        number_of_features: int,
        number_of_samples: int,
    ) -> None:
        """
        Log SHAP statistics.

        Parameters
        ----------
        number_of_features : int
        number_of_samples : int
        """
        logger.info("Logging SHAP metrics.")

        self.log_parameters(
            {
                "shap_features": number_of_features,
                "shap_samples": number_of_samples,
            }
        )

    # ------------------------------------------------------------------
    # Timing
    # ------------------------------------------------------------------

    def log_execution_time(
        self,
        stage: str,
        execution_time: float,
    ) -> None:
        """
        Log pipeline execution time.

        Parameters
        ----------
        stage : str
            Pipeline stage.
        execution_time : float
            Execution time in seconds.
        """
        logger.info(
            "Logging execution time for stage '%s'.",
            stage,
        )

        self.log_metric(
            f"{stage}_execution_time_seconds",
            execution_time,
        )