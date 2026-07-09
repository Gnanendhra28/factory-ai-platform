"""
Search space definitions for SmartFactory AI.

This module centralizes all Optuna hyperparameter search spaces.
Each function returns a dictionary of sampled parameters for one model.

Adding a new model only requires adding one new function.
"""

from __future__ import annotations

from typing import Dict

import optuna


class SearchSpaceFactory:
    """
    Factory responsible for generating hyperparameter
    search spaces for supported machine learning models.
    """

    @staticmethod
    def random_forest(trial: optuna.Trial) -> Dict:
        """
        Random Forest search space.
        """

        return {

            "n_estimators": trial.suggest_int(
                "rf_n_estimators",
                100,
                700,
                step=100,
            ),

            "max_depth": trial.suggest_int(
                "rf_max_depth",
                4,
                30,
            ),

            "min_samples_split": trial.suggest_int(
                "rf_min_samples_split",
                2,
                20,
            ),

            "min_samples_leaf": trial.suggest_int(
                "rf_min_samples_leaf",
                1,
                10,
            ),

            "max_features": trial.suggest_categorical(
                "rf_max_features",
                [
                    "sqrt",
                    "log2",
                    None,
                ],
            ),

            "bootstrap": trial.suggest_categorical(
                "rf_bootstrap",
                [
                    True,
                    False,
                ],
            ),
        }

    @staticmethod
    def xgboost(trial: optuna.Trial) -> Dict:
        """
        XGBoost search space.
        """

        return {

            "n_estimators": trial.suggest_int(
                "xgb_n_estimators",
                100,
                600,
                step=50,
            ),

            "learning_rate": trial.suggest_float(
                "xgb_learning_rate",
                0.01,
                0.3,
                log=True,
            ),

            "max_depth": trial.suggest_int(
                "xgb_max_depth",
                3,
                12,
            ),

            "subsample": trial.suggest_float(
                "xgb_subsample",
                0.6,
                1.0,
            ),

            "colsample_bytree": trial.suggest_float(
                "xgb_colsample_bytree",
                0.6,
                1.0,
            ),

            "gamma": trial.suggest_float(
                "xgb_gamma",
                0,
                5,
            ),

            "reg_alpha": trial.suggest_float(
                "xgb_reg_alpha",
                0,
                10,
            ),

            "reg_lambda": trial.suggest_float(
                "xgb_reg_lambda",
                0,
                10,
            ),
        }

    @staticmethod
    def lightgbm(trial: optuna.Trial) -> Dict:
        """
        LightGBM search space.
        """

        return {

            "n_estimators": trial.suggest_int(
                "lgb_n_estimators",
                100,
                600,
                step=50,
            ),

            "learning_rate": trial.suggest_float(
                "lgb_learning_rate",
                0.01,
                0.3,
                log=True,
            ),

            "num_leaves": trial.suggest_int(
                "lgb_num_leaves",
                20,
                200,
            ),

            "max_depth": trial.suggest_int(
                "lgb_max_depth",
                -1,
                20,
            ),

            "min_child_samples": trial.suggest_int(
                "lgb_min_child_samples",
                5,
                100,
            ),

            "subsample": trial.suggest_float(
                "lgb_subsample",
                0.6,
                1.0,
            ),

            "colsample_bytree": trial.suggest_float(
                "lgb_colsample_bytree",
                0.6,
                1.0,
            ),

            "reg_alpha": trial.suggest_float(
                "lgb_reg_alpha",
                0,
                10,
            ),

            "reg_lambda": trial.suggest_float(
                "lgb_reg_lambda",
                0,
                10,
            ),
        }

    @staticmethod
    def get_search_space(
        model_name: str,
        trial: optuna.Trial,
    ) -> Dict:
        """
        Returns search space for requested model.
        """

        mapping = {

            "random_forest": SearchSpaceFactory.random_forest,

            "xgboost": SearchSpaceFactory.xgboost,

            "lightgbm": SearchSpaceFactory.lightgbm,
        }

        if model_name not in mapping:

            raise ValueError(
                f"Unsupported model : {model_name}"
            )

        return mapping[model_name](trial)