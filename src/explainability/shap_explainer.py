"""
Enterprise SHAP Explainer for SmartFactory AI.

This module provides a unified interface for generating SHAP
explanations for trained Scikit-Learn pipelines.

Supported Models
----------------
- Random Forest
- XGBoost
- LightGBM
- Logistic Regression

Responsibilities
----------------
- Extract trained estimator from pipeline
- Select the appropriate SHAP explainer
- Compute SHAP values
- Expose reusable APIs for explainability

This module intentionally does not generate plots or reports.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

logger = logging.getLogger(__name__)


class SHAPExplainer:
    """
    Enterprise wrapper around SHAP explainers.

    Parameters
    ----------
    pipeline:
        Trained Scikit-Learn pipeline.

    X:
        Dataset used for computing explanations.
    """

    def __init__(
        self,
        pipeline: Pipeline,
        X: pd.DataFrame,
    ) -> None:

        self.pipeline = pipeline

        self.X = X

        self.model = self._extract_model()

        if "preprocessor" in self.pipeline.named_steps:

            preprocessor = self.pipeline.named_steps["preprocessor"]

            try:

                self.feature_names = list(preprocessor.get_feature_names_out())

                logger.info("Using transformed feature names from preprocessor.")

            except (AttributeError, NotImplementedError):

                logger.warning(
                    "Preprocessor does not support "
                    "get_feature_names_out(). "
                    "Falling back to original columns."
                )

                self.feature_names = list(self.X.columns)

        else:

            self.feature_names = list(self.X.columns)

        # ---------------------------------------------------------
        # Cache transformed feature matrix
        # ---------------------------------------------------------

        self.transformed_X = self._transform_features()

        # ---------------------------------------------------------
        # Create SHAP explainer
        # ---------------------------------------------------------

        self.explainer = self._create_explainer()

        logger.info(
            "Initialized SHAPExplainer for %s",
            self.model.__class__.__name__,
        )

    # ---------------------------------------------------------
    # Validation
    # ---------------------------------------------------------

    def _extract_model(self):
        """
        Extract trained estimator from pipeline.
        """

        if not isinstance(
            self.pipeline,
            Pipeline,
        ):
            raise TypeError("Expected a sklearn Pipeline.")

        if "model" not in self.pipeline.named_steps:
            raise ValueError("Pipeline must contain a 'model' step.")

        model = self.pipeline.named_steps["model"]

        return model

    # ---------------------------------------------------------
    # Explainer Factory
    # ---------------------------------------------------------

    def _create_explainer(self):
        """
        Automatically create the appropriate SHAP explainer.
        """

        logger.info("Selecting SHAP explainer...")

        if isinstance(
            self.model,
            (
                RandomForestClassifier,
                XGBClassifier,
                LGBMClassifier,
            ),
        ):

            logger.info("Using TreeExplainer.")

            return shap.TreeExplainer(
                self.model,
            )

        if isinstance(
            self.model,
            LogisticRegression,
        ):

            logger.info("Using LinearExplainer.")

            return shap.LinearExplainer(
                self.model,
                self.transformed_X,
            )

        raise TypeError("Unsupported model type: " f"{type(self.model).__name__}")

    # ---------------------------------------------------------
    # Properties
    # ---------------------------------------------------------

    @property
    def estimator_name(
        self,
    ) -> str:
        """
        Return estimator name.
        """

        return self.model.__class__.__name__

    @property
    def number_of_features(
        self,
    ) -> int:
        """
        Number of input features.
        """

        return len(self.feature_names)

    @property
    def features(
        self,
    ) -> list[str]:
        """
        Feature names.
        """

        return self.feature_names

    # ---------------------------------------------------------
    # SHAP Value Computation
    # ---------------------------------------------------------

    def compute_shap_values(
        self,
    ) -> Any:
        """
        Compute SHAP values for the dataset.

        Returns
        -------
        Any
            SHAP values returned by the selected explainer.
        """

        logger.info("Computing SHAP values...")

        transformed_X = self._transform_features()

        shap_values = self.explainer(transformed_X)

        logger.info("SHAP values computed successfully.")

        return shap_values

    # ---------------------------------------------------------
    # Feature Transformation
    # ---------------------------------------------------------

    def _transform_features(
        self,
    ) -> pd.DataFrame | np.ndarray:
        """
        Apply preprocessing pipeline if present.

        Returns
        -------
        pd.DataFrame | np.ndarray
        """

        if "preprocessor" not in self.pipeline.named_steps:

            return self.X

        logger.info("Transforming features using pipeline preprocessor.")

        transformed = self.pipeline.named_steps["preprocessor"].transform(self.X)

        return transformed

    # ---------------------------------------------------------
    # Prediction APIs
    # ---------------------------------------------------------

    def predict(
        self,
        X: pd.DataFrame,
    ) -> np.ndarray:
        """
        Predict class labels.
        """

        return self.pipeline.predict(
            X,
        )

    def predict_proba(
        self,
        X: pd.DataFrame,
    ) -> np.ndarray:
        """
        Predict class probabilities.
        """

        return self.pipeline.predict_proba(
            X,
        )

    # ---------------------------------------------------------
    # Instance Explanation
    # ---------------------------------------------------------

    def explain_instance(
        self,
        index: int,
    ) -> Any:
        """
        Return SHAP explanation for one sample.

        Parameters
        ----------
        index:
            Row index.

        Returns
        -------
        shap.Explanation
        """

        explanation = self.shap_values[index]

        # SHAP >= 0.45 returns multi-output explanations
        if hasattr(explanation, "values") and explanation.values.ndim == 2:
            logger.info(
                "Selecting positive class explanation for instance %d",
                index,
            )

            explanation = explanation[..., 1]

        return explanation

    # ---------------------------------------------------------
    # Expected Value
    # ---------------------------------------------------------

    @property
    def expected_value(
        self,
    ) -> Any:
        """
        Return expected value for the model.
        """

        value = self.explainer.expected_value

        if hasattr(value, "__len__"):

            return value[1]

        return value

    # ---------------------------------------------------------
    # SHAP Values Property
    # ---------------------------------------------------------

    @property
    def shap_values(
        self,
    ) -> Any:
        """
        Return cached SHAP values or compute if not available.
        """

        if not hasattr(self, "_cached_shap_values"):

            self._cached_shap_values = self.compute_shap_values()

        return self._cached_shap_values

    # ---------------------------------------------------------
    # Summary
    # ---------------------------------------------------------

    def summary(
        self,
    ) -> dict[str, Any]:
        """
        Return explainer metadata.

        Returns
        -------
        dict
        """

        return {
            "estimator": self.estimator_name,
            "number_of_features": self.number_of_features,
            "feature_names": self.feature_names,
            "explainer": self.explainer.__class__.__name__,
        }
