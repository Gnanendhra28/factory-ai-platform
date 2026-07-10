"""
Enterprise Optuna objective function for SmartFactory AI.

This module implements the Optuna objective function used for
hyperparameter optimization of machine learning models.
"""

from __future__ import annotations

import logging

import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score

import optuna
from src.config.settings import RANDOM_STATE
from src.evaluation.model_factory import build_model_pipelines

from .search_space import SearchSpace


logger = logging.getLogger(__name__)


class ObjectiveFunction:
    """
    Enterprise Optuna objective function.

    Parameters
    ----------
    X : pd.DataFrame
        Training feature matrix.

    y : pd.Series
        Target labels.

    model_name : str
        Model name returned by build_model_pipelines().

    scoring : str, default="f1"
        Optimization metric.
    """

    def __init__(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        model_name: str,
        scoring: str = "f1",
    ) -> None:

        self.X = X
        self.y = y
        self.model_name = model_name
        self.scoring = scoring

    # ==========================================================
    # Objective Function
    # ==========================================================

    def __call__(
        self,
        trial: optuna.Trial,
    ) -> float:
        """
        Execute one Optuna trial.

        Parameters
        ----------
        trial : optuna.Trial

        Returns
        -------
        float
            Mean cross-validation score.
        """

        logger.info(
            "Trial %d | Optimizing '%s'",
            trial.number,
            self.model_name,
        )

        pipelines = build_model_pipelines(
            X=self.X,
            random_state=RANDOM_STATE,
        )

        if self.model_name not in pipelines:
            raise ValueError(
                f"Unknown model '{self.model_name}'. "
                f"Available models: {list(pipelines.keys())}"
            )

        model = pipelines[self.model_name]

        params = SearchSpace.get(
            model_name=self.model_name,
            trial=trial,
        )

        model.set_params(**params)

        cv = StratifiedKFold(
            n_splits=5,
            shuffle=True,
            random_state=RANDOM_STATE,
        )

        scores = cross_val_score(
            estimator=model,
            X=self.X,
            y=self.y,
            scoring=self.scoring,
            cv=cv,
            n_jobs=-1,
            error_score="raise",
        )

        mean_score = float(scores.mean())

        trial.set_user_attr(
            "mean_score",
            mean_score,
        )

        trial.set_user_attr(
            "std_score",
            float(scores.std()),
        )

        logger.info(
            "Trial %d completed | Mean %s = %.6f",
            trial.number,
            self.scoring.upper(),
            mean_score,
        )

        return mean_score

    # ==========================================================
    # Helper
    # ==========================================================

    @staticmethod
    def direction() -> str:
        """
        Return optimization direction.

        Returns
        -------
        str
        """

        return "maximize"
