"""
Enterprise Feature Importance Analyzer for SmartFactory AI.

This module computes feature importance using SHAP values.

Responsibilities
----------------
- Compute mean absolute SHAP values
- Rank features
- Produce importance dataframe

This module intentionally does not generate plots.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .shap_explainer import SHAPExplainer

logger = logging.getLogger(__name__)


class FeatureImportanceAnalyzer:
    """
    Analyze global feature importance using SHAP.

    Parameters
    ----------
    explainer:
        Initialized SHAPExplainer.

    output_dir:
        Directory for exported artifacts.
    """

    def __init__(
        self,
        explainer: SHAPExplainer,
        output_dir: Path,
    ) -> None:

        self.explainer = explainer

        self.output_dir = output_dir

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        logger.info(
            "FeatureImportanceAnalyzer initialized."
        )

    # ---------------------------------------------------------
    # SHAP Values
    # ---------------------------------------------------------

    def _extract_shap_matrix(
        self,
    ) -> np.ndarray:
        """
        Extract SHAP value matrix.

        Returns
        -------
        np.ndarray
        """

        logger.info(
            "Extracting SHAP values..."
        )

        shap_values = self.explainer.shap_values

        if hasattr(
            shap_values,
            "values",
        ):

            values = shap_values.values

        else:

            values = shap_values

        values = np.asarray(values)

        # Binary classification may produce
        # (samples, features, classes)
        if values.ndim == 3:

            logger.info(
                "Detected 3D SHAP values. "
                "Averaging across classes."
            )

            values = np.mean(
                values,
                axis=2,
            )
        logger.info(
            "SHAP matrix shape: %s",
            values.shape,
        )
        return values

    # ---------------------------------------------------------
    # Importance DataFrame
    # ---------------------------------------------------------
    def compute_importance(
        self,
    ) -> pd.DataFrame:
        """
        Compute global feature importance.

        Returns
        -------
        pd.DataFrame
        """

        logger.info(
            "Computing feature importance..."
        )

        shap_matrix = self._extract_shap_matrix()

        importance = np.abs(
            shap_matrix
        ).mean(
            axis=0,
        )

        dataframe = pd.DataFrame(
            {
                "feature": self.explainer.features,
                "importance": importance,
            }
        )

        dataframe = dataframe.sort_values(
            by="importance",
            ascending=False,
        ).reset_index(
            drop=True,
        )

        dataframe["rank"] = (
            dataframe.index + 1
        )

        logger.info(
            "Computed importance for %d features.",
            len(dataframe),
        )

        return dataframe
    # ---------------------------------------------------------
    # Top Features
    # ---------------------------------------------------------

    def top_features(
        self,
        n: int = 10,
    ) -> pd.DataFrame:
        """
        Return the top N most important features.

        Parameters
        ----------
        n:
            Number of features.

        Returns
        -------
        pd.DataFrame
        """

        return self.compute_importance().head(
            n,
        )

    # ---------------------------------------------------------
    # Export
    # ---------------------------------------------------------

    def save_csv(
        self,
        filename: str = "feature_importance.csv",
    ) -> Path:
        """
        Save feature importance as CSV.

        Parameters
        ----------
        filename:
            Output filename.

        Returns
        -------
        Path
        """

        dataframe = self.compute_importance()

        output_path = self.output_dir / filename

        dataframe.to_csv(
            output_path,
            index=False,
        )

        logger.info(
            "Saved feature importance to %s",
            output_path,
        )

        return output_path

    # ---------------------------------------------------------
    # Statistics
    # ---------------------------------------------------------

    def summary(
        self,
    ) -> dict:
        """
        Return summary statistics.

        Returns
        -------
        dict
        """

        dataframe = self.compute_importance()

        return {

            "number_of_features": len(
                dataframe,
            ),

            "most_important_feature":
                dataframe.iloc[0][
                    "feature"
                ],

            "highest_importance":
                float(
                    dataframe.iloc[0][
                        "importance"
                    ]
                ),

            "least_important_feature":
                dataframe.iloc[-1][
                    "feature"
                ],

            "lowest_importance":
                float(
                    dataframe.iloc[-1][
                        "importance"
                    ]
                ),

            "mean_importance":
                float(
                    dataframe[
                        "importance"
                    ].mean()
                ),

            "median_importance":
                float(
                    dataframe[
                        "importance"
                    ].median()
                ),

        }

    # ---------------------------------------------------------
    # Convenience
    # ---------------------------------------------------------

    @property
    def dataframe(
        self,
    ) -> pd.DataFrame:
        """
        Cached feature importance DataFrame.

        Returns
        -------
        pd.DataFrame
        """

        return self.compute_importance()

    @property
    def features(
        self,
    ) -> list[str]:
        """
        Ordered feature names.

        Returns
        -------
        list[str]
        """

        return self.dataframe[
            "feature"
        ].tolist()

    @property
    def importance_scores(
        self,
    ) -> list[float]:
        """
        Ordered importance scores.

        Returns
        -------
        list[float]
        """

        return self.dataframe[
            "importance"
        ].tolist()