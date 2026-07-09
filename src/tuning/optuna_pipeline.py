"""
Enterprise Optuna Pipeline for SmartFactory AI.

This module orchestrates the complete hyperparameter optimization workflow.

Responsibilities
----------------
1. Create an Optuna tuner.
2. Execute Bayesian optimization.
3. Train the best model.
4. Generate optimization reports.
5. Return optimization artifacts.

This module contains orchestration logic only.
It intentionally delegates optimization, reporting,
and search-space generation to dedicated modules.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.pipeline import Pipeline

from src.config.settings import (
    MODELS_DIR,
    REPORTS_DIR,
)

from .reports import OptunaReportGenerator
from .tuner import OptunaTuner

logger = logging.getLogger(__name__)


class OptunaPipeline:
    """
    High-level orchestration class for Optuna optimization.

    Parameters
    ----------
    model_name : str
        Model to optimize.

    pipeline : Pipeline
        Scikit-Learn pipeline.

    X : pd.DataFrame
        Training features.

    y : pd.Series
        Training labels.
    """

    def __init__(
        self,
        model_name: str,
        pipeline: Pipeline,
        X: pd.DataFrame,
        y: pd.Series,
    ) -> None:

        self.model_name = model_name.lower().strip()

        self.pipeline = pipeline

        self.X = X

        self.y = y

        self.report_dir = REPORTS_DIR / "tuning" / self.model_name

        self.model_dir = MODELS_DIR

        self._validate_inputs()

    # ---------------------------------------------------------
    # Validation
    # ---------------------------------------------------------

    def _validate_inputs(self) -> None:
        """
        Validate constructor arguments.
        """

        supported_models = {
            "random_forest",
            "xgboost",
            "lightgbm",
        }

        if self.model_name not in supported_models:
            raise ValueError(
                f"Unsupported model '{self.model_name}'. "
                f"Supported models: {sorted(supported_models)}"
            )

        if self.X.empty:
            raise ValueError("Training features are empty.")

        if self.y.empty:
            raise ValueError("Training labels are empty.")

        if len(self.X) != len(self.y):
            raise ValueError(
                "X and y must contain the same number of samples."
            )

    # ---------------------------------------------------------
    # Directory Helpers
    # ---------------------------------------------------------

    def _create_directories(self) -> None:
        """
        Create required output directories.
        """

        self.report_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.model_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

    # ---------------------------------------------------------
    # Properties
    # ---------------------------------------------------------

    @property
    def model_output_path(self) -> Path:
        """
        Optimized model output path.
        """

        return (
            self.model_dir
            / f"{self.model_name}_optimized.pkl"
        )

    @property
    def report_output_directory(self) -> Path:
        """
        Directory containing tuning reports.
        """

        return self.report_dir

    # ---------------------------------------------------------
    # Public API
    # ---------------------------------------------------------

    def run(
        self,
        n_trials: int = 50,
    ) -> dict[str, Any]:
        """
        Execute the complete optimization workflow.

        Workflow
        --------
        1. Create output directories.
        2. Optimize hyperparameters.
        3. Train best model.
        4. Generate reports.
        5. Return optimization artifacts.
        """
                
        self._create_directories()

        logger.info(
            "Starting Optuna optimization for model '%s'.",
            self.model_name,
        )

        try:

            tuner = OptunaTuner(
                model_name=self.model_name,
                pipeline=self.pipeline,
                X=self.X,
                y=self.y,
            )

            study = tuner.optimize(
                n_trials=n_trials,
            )

            optimized_pipeline = tuner.train_best_model(
                study,
            )

            report_generator = OptunaReportGenerator(
                study=study,
                output_dir=self.report_output_directory,
                model_name=self.model_name,
            )

            report_generator.generate_all()

            logger.info(
                "Optimization completed successfully for '%s'.",
                self.model_name,
            )

            logger.info(
                "Best Trial : %d",
                study.best_trial.number,
            )

            logger.info(
                "Best Score : %.6f",
                study.best_value,
            )

            logger.info(
                "Best Parameters : %s",
                study.best_trial.params,
            )

            return {

                "study": study,

                "pipeline": optimized_pipeline,

                "best_trial": study.best_trial,

                "best_score": study.best_value,

                "best_parameters": study.best_trial.params,

                "model_path": self.model_output_path,

                "report_directory": self.report_output_directory,

            }

        except Exception:

            logger.exception(
                "Optuna optimization failed for model '%s'.",
                self.model_name,
            )

            raise