"""
Optuna objective functions for SmartFactory AI.

This module evaluates a single Optuna trial by:
1. Sampling hyperparameters.
2. Building the estimator.
3. Running Stratified K-Fold Cross Validation.
4. Returning the mean F1 score.

The objective is intentionally stateless so that it can be reused by
different tuning pipelines.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import optuna

from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier

from src.tuning.search_spaces import SearchSpaceFactory


class ObjectiveFactory:
    """
    Factory for creating Optuna objective functions.
    """

    def __init__(
        self,
        model_name: str,
        pipeline,
        X,
        y,
        random_state: int = 42,
        n_splits: int = 5,
    ):

        self.model_name = model_name
        self.pipeline = pipeline

        self.X = X
        self.y = y

        self.random_state = random_state
        self.n_splits = n_splits

        self.cv = StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=random_state,
        )

    def __call__(self, trial: optuna.Trial) -> float:
        """
        Optuna objective function.
        """

        params = SearchSpaceFactory.get_search_space(
            self.model_name,
            trial,
        )

        estimator = self._build_estimator(params)

        scores = []

        for train_idx, valid_idx in self.cv.split(
            self.X,
            self.y,
        ):

            X_train = self.X.iloc[train_idx]

            X_valid = self.X.iloc[valid_idx]

            y_train = self.y.iloc[train_idx]

            y_valid = self.y.iloc[valid_idx]

            pipeline = clone(self.pipeline)

            pipeline.named_steps["model"] = estimator

            pipeline.fit(
                X_train,
                y_train,
            )

            predictions = pipeline.predict(
                X_valid,
            )

            scores.append(

                f1_score(
                    y_valid,
                    predictions,
                    zero_division=0,
                )

            )

        return float(np.mean(scores))

    def _build_estimator(
        self,
        params: Dict,
    ):
        """
        Create estimator using sampled parameters.
        """

        if self.model_name == "random_forest":

            return RandomForestClassifier(

                random_state=self.random_state,

                n_jobs=-1,

                **params,

            )

        if self.model_name == "xgboost":

            return XGBClassifier(

                random_state=self.random_state,

                objective="binary:logistic",

                eval_metric="logloss",

                n_jobs=-1,

                **params,

            )

        if self.model_name == "lightgbm":

            return LGBMClassifier(

                random_state=self.random_state,

                n_jobs=-1,

                verbosity=-1,

                **params,

            )

        raise ValueError(
            f"Unknown model : {self.model_name}"
        )