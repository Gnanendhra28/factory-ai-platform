"""
Enterprise Optuna Tuner for SmartFactory AI.

Responsibilities
----------------
1. Create persistent Optuna studies.
2. Resume interrupted studies.
3. Execute optimization.
4. Persist studies.
5. Expose optimization results.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import optuna
import pandas as pd

from src.config.settings import (
    DATABASE_DIR,
    OPTUNA_STUDIES_DIR,
    RANDOM_STATE,
)

from .objective import ObjectiveFunction

logger = logging.getLogger(__name__)


class OptunaTuner:
    """
    Enterprise Optuna tuner.

    Parameters
    ----------
    X:
        Training feature matrix.

    y:
        Target labels.

    model_name:
        Model to optimize.
    """

    def __init__(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        model_name: str,
        study_name: str | None = None,
    ) -> None:

        self.X = X
        self.y = y
        self.model_name = model_name

        self.study_name = (
            study_name
            or f"{model_name}_optimization"
        )

        DATABASE_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        OPTUNA_STUDIES_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.database_path = DATABASE_DIR / "optuna.db"

        self.storage = (
            f"sqlite:///{self.database_path.as_posix()}"
        )

        self.study: optuna.Study | None = None

    # ==========================================================
    # Study Creation
    # ==========================================================

    def create_study(
        self,
    ) -> optuna.Study:
        """
        Create or resume an Optuna study.
        """

        logger.info(
            "Creating study '%s'.",
            self.study_name,
        )

        sampler = optuna.samplers.TPESampler(
            seed=RANDOM_STATE,
        )

        pruner = optuna.pruners.MedianPruner()

        self.study = optuna.create_study(
            study_name=self.study_name,
            direction="maximize",
            sampler=sampler,
            pruner=pruner,
            storage=self.storage,
            load_if_exists=True,
        )

        logger.info(
            "Study ready."
        )

        return self.study

    # ==========================================================
    # Optimization
    # ==========================================================

    def optimize(
        self,
        n_trials: int = 50,
        timeout: int | None = None,
        scoring: str = "f1",
        show_progress_bar: bool = True,
    ) -> optuna.Study:
        """
        Execute Optuna optimization.
        """

        if self.study is None:
            self.create_study()

        assert self.study is not None

        logger.info(
            "Starting optimization for '%s'.",
            self.model_name,
        )

        objective = ObjectiveFunction(
            X=self.X,
            y=self.y,
            model_name=self.model_name,
            scoring=scoring,
        )

        self.study.optimize(
            objective,
            n_trials=n_trials,
            timeout=timeout,
            gc_after_trial=True,
            show_progress_bar=show_progress_bar,
        )

        logger.info(
            "Optimization completed."
        )

        logger.info(
            "Best Score : %.6f",
            self.study.best_value,
        )

        logger.info(
            "Best Trial : %d",
            self.study.best_trial.number,
        )

        return self.study

    # ==========================================================
    # Results
    # ==========================================================

    @property
    def best_trial(
        self,
    ) -> optuna.trial.FrozenTrial:

        if self.study is None:
            raise RuntimeError(
                "Optimization has not been executed."
            )

        return self.study.best_trial

    @property
    def best_params(
        self,
    ) -> dict[str, Any]:

        if self.study is None:
            raise RuntimeError(
                "Optimization has not been executed."
            )

        return self.study.best_params

    @property
    def best_score(
        self,
    ) -> float:

        if self.study is None:
            raise RuntimeError(
                "Optimization has not been executed."
            )

        return float(
            self.study.best_value
        )

    @property
    def trials_dataframe(
        self,
    ) -> pd.DataFrame:

        if self.study is None:
            raise RuntimeError(
                "Optimization has not been executed."
            )

        return self.study.trials_dataframe()

    # ==========================================================
    # Persistence
    # ==========================================================

    def save(
        self,
    ) -> Path:
        """
        Save Optuna study using Joblib.

        Returns
        -------
        Path
        """

        if self.study is None:
            raise RuntimeError(
                "No study available."
            )

        output_path = (
            OPTUNA_STUDIES_DIR
            / f"{self.study_name}.pkl"
        )

        joblib.dump(
            self.study,
            output_path,
        )

        logger.info(
            "Study saved to %s",
            output_path,
        )

        return output_path

    @staticmethod
    def load(
        study_path: str | Path,
    ) -> optuna.Study:
        """
        Load an Optuna study.
        """

        study_path = Path(study_path)

        logger.info(
            "Loading study from %s",
            study_path,
        )

        return joblib.load(
            study_path,
        )

    # ==========================================================
    # Summary
    # ==========================================================

    def summary(
        self,
    ) -> dict[str, Any]:
        """
        Return optimization summary.
        """

        if self.study is None:
            raise RuntimeError(
                "No study available."
            )

        return {
            "study_name": self.study.study_name,
            "best_trial": self.study.best_trial.number,
            "best_score": float(
                self.study.best_value
            ),
            "best_parameters": self.study.best_params,
            "number_of_trials": len(
                self.study.trials
            ),
            "database": str(
                self.database_path
            ),
        }