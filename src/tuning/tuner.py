"""
Enterprise Optuna tuner for SmartFactory AI.

Responsibilities
----------------
- Create / Resume Optuna study
- Execute optimization
- Train best model
- Save study
- Save best model
- Save best parameters

This module intentionally does not contain:
- Search spaces
- Cross validation
- Plotting
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import optuna

from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner

from src.config.settings import (
    MODELS_DIR,
    REPORTS_DIR,
    RANDOM_STATE,
)

from .objective import ObjectiveFactory


logger = logging.getLogger(__name__)


class OptunaTuner:

    def __init__(

        self,

        model_name: str,

        pipeline,

        X,

        y,

        random_state: int = RANDOM_STATE,

    ):

        self.model_name = model_name

        self.pipeline = pipeline

        self.X = X

        self.y = y

        self.random_state = random_state

    # -------------------------------------------------------------

    def optimize(

        self,

        n_trials: int = 50,

    ) -> optuna.study.Study:

        """
        Execute hyperparameter optimization.
        """

        storage = (
            REPORTS_DIR /
            f"{self.model_name}_study.db"
        )

        study = optuna.create_study(

            direction="maximize",

            study_name=self.model_name,

            storage=f"sqlite:///{storage}",

            load_if_exists=True,

            sampler=TPESampler(

                seed=self.random_state,

            ),

            pruner=MedianPruner(),

        )

        objective = ObjectiveFactory(

            model_name=self.model_name,

            pipeline=self.pipeline,

            X=self.X,

            y=self.y,

            random_state=self.random_state,

        )

        logger.info(
            "Starting optimization for %s",
            self.model_name,
        )

        study.optimize(

            objective,

            n_trials=n_trials,

            gc_after_trial=True,

        )

        logger.info(
            "Optimization Finished"
        )

        self._save_best_parameters(study)

        return study

    # -------------------------------------------------------------

    def train_best_model(

        self,

        study,

    ):

        """
        Train final model using
        best hyperparameters.
        """

        best_params = study.best_trial.params

        pipeline = self.pipeline

        estimator = pipeline.named_steps["model"]

        cleaned = self._remove_prefixes(
            best_params,
        )

        estimator.set_params(
            **cleaned
        )

        pipeline.fit(

            self.X,

            self.y,

        )

        output = (

            MODELS_DIR /

            f"{self.model_name}_optimized.pkl"

        )

        joblib.dump(

            pipeline,

            output,

        )

        logger.info(
            "Saved optimized model : %s",
            output,
        )

        return pipeline

    # -------------------------------------------------------------

    def _save_best_parameters(

        self,

        study,

    ):

        REPORTS_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        output = (

            REPORTS_DIR /

            f"{self.model_name}_best_parameters.json"

        )

        cleaned = self._remove_prefixes(
            study.best_trial.params
        )

        with open(

            output,

            "w",

            encoding="utf-8",

        ) as fp:

            json.dump(

                cleaned,

                fp,

                indent=4,

            )

    # -------------------------------------------------------------

    @staticmethod

    def _remove_prefixes(
        params: dict,
    ) -> dict:

        cleaned = {}

        for key, value in params.items():

            if "_" in key:

                cleaned[
                    key.split("_", 1)[1]
                ] = value

            else:

                cleaned[key] = value

        return cleaned