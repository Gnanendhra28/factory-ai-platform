"""
Enterprise hyperparameter search spaces for SmartFactory AI.

This module defines Optuna search spaces for all supported machine
learning models used in the SmartFactory AI Platform.

Supported Models
----------------
- Logistic Regression
- Random Forest
- XGBoost
- LightGBM
"""

from __future__ import annotations

from typing import Any

import optuna


class SearchSpace:
    """
    Enterprise Optuna search-space provider.

    This class centralizes every hyperparameter range used during
    optimization. All parameter names are compatible with the
    sklearn Pipeline defined in model_factory.py.
    """

    @staticmethod
    def logistic_regression(
        trial: optuna.Trial,
    ) -> dict[str, Any]:
        """
        Search space for Logistic Regression.
        """

        return {
            "model__C": trial.suggest_float(
                "C",
                1e-3,
                100.0,
                log=True,
            ),
            "model__solver": trial.suggest_categorical(
                "solver",
                [
                    "lbfgs",
                    "liblinear",
                ],
            ),
            "model__max_iter": trial.suggest_int(
                "max_iter",
                500,
                3000,
                step=250,
            ),
        }

    @staticmethod
    def random_forest(
        trial: optuna.Trial,
    ) -> dict[str, Any]:
        """
        Search space for Random Forest.
        """

        return {
            "model__n_estimators": trial.suggest_int(
                "n_estimators",
                100,
                600,
                step=50,
            ),
            "model__max_depth": trial.suggest_int(
                "max_depth",
                3,
                30,
            ),
            "model__min_samples_split": trial.suggest_int(
                "min_samples_split",
                2,
                20,
            ),
            "model__min_samples_leaf": trial.suggest_int(
                "min_samples_leaf",
                1,
                10,
            ),
            "model__max_features": trial.suggest_categorical(
                "max_features",
                [
                    "sqrt",
                    "log2",
                    None,
                ],
            ),
        }

    @staticmethod
    def xgboost(
        trial: optuna.Trial,
    ) -> dict[str, Any]:
        """
        Search space for XGBoost.
        """

        return {
            "model__n_estimators": trial.suggest_int(
                "n_estimators",
                100,
                700,
                step=50,
            ),
            "model__learning_rate": trial.suggest_float(
                "learning_rate",
                0.01,
                0.30,
                log=True,
            ),
            "model__max_depth": trial.suggest_int(
                "max_depth",
                3,
                12,
            ),
            "model__subsample": trial.suggest_float(
                "subsample",
                0.6,
                1.0,
            ),
            "model__colsample_bytree": trial.suggest_float(
                "colsample_bytree",
                0.6,
                1.0,
            ),
            "model__reg_alpha": trial.suggest_float(
                "reg_alpha",
                0.0,
                5.0,
            ),
            "model__reg_lambda": trial.suggest_float(
                "reg_lambda",
                0.1,
                10.0,
                log=True,
            ),
        }

    @staticmethod
    def lightgbm(
        trial: optuna.Trial,
    ) -> dict[str, Any]:
        """
        Search space for LightGBM.
        """

        return {
            "model__n_estimators": trial.suggest_int(
                "n_estimators",
                100,
                700,
                step=50,
            ),
            "model__learning_rate": trial.suggest_float(
                "learning_rate",
                0.01,
                0.30,
                log=True,
            ),
            "model__num_leaves": trial.suggest_int(
                "num_leaves",
                20,
                256,
            ),
            "model__max_depth": trial.suggest_int(
                "max_depth",
                -1,
                20,
            ),
            "model__subsample": trial.suggest_float(
                "subsample",
                0.6,
                1.0,
            ),
            "model__colsample_bytree": trial.suggest_float(
                "colsample_bytree",
                0.6,
                1.0,
            ),
        }

    @classmethod
    def get(
        cls,
        model_name: str,
        trial: optuna.Trial,
    ) -> dict[str, Any]:
        """
        Return the search space for the requested model.

        Parameters
        ----------
        model_name : str
            Model name returned by build_model_pipelines().

        trial : optuna.Trial
            Active Optuna trial.

        Returns
        -------
        dict[str, Any]
            Parameter dictionary compatible with
            sklearn Pipeline.set_params().
        """

        search_spaces = {
            "logistic_regression": cls.logistic_regression,
            "random_forest": cls.random_forest,
            "xgboost": cls.xgboost,
            "lightgbm": cls.lightgbm,
        }

        if model_name not in search_spaces:
            raise ValueError(
                f"Unsupported model '{model_name}'. "
                f"Supported models: {list(search_spaces.keys())}"
            )

        return search_spaces[model_name](trial)
