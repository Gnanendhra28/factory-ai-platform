"""
Global SHAP explanation utilities for SmartFactory AI.

This module generates global (dataset-level) explanations
using SHAP values.

Responsibilities
----------------
- SHAP Summary Plot
- SHAP Bar Plot
- SHAP Beeswarm Plot
- Dataset-level explanations

This module intentionally does not compute SHAP values.
"""

from __future__ import annotations

import copy
import logging
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import shap

from .feature_importance import (
    FeatureImportanceAnalyzer,
)
from .shap_explainer import SHAPExplainer


logger = logging.getLogger(__name__)


class GlobalExplanationGenerator:
    """
    Generate global SHAP explanations.

    Parameters
    ----------
    explainer:
        Initialized SHAPExplainer.

    feature_importance:
        Initialized FeatureImportanceAnalyzer.

    output_dir:
        Directory where plots are saved.
    """

    def __init__(
        self,
        explainer: SHAPExplainer,
        feature_importance: FeatureImportanceAnalyzer,
        output_dir: Path,
    ) -> None:

        self.explainer = explainer

        self.feature_importance = feature_importance

        self.output_dir = output_dir

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        logger.info("GlobalExplanationGenerator initialized.")

    # ---------------------------------------------------------
    # Internal Helper
    # ---------------------------------------------------------

    import copy
    import numpy as np

    def _shap_values(
        self,
    ):
        """
        Return SHAP values compatible with SHAP plotting.
        """

        explanation = copy.deepcopy(
            self.explainer.shap_values
        )

        if (
            hasattr(explanation, "values")
            and isinstance(explanation.values, np.ndarray)
            and explanation.values.ndim == 3
        ):
            logger.info(
                "Converting 3D SHAP values to 2D for visualization."
            )
            explanation.values = explanation.values[:, :, 1]
            if (
                hasattr(explanation, "base_values")
                and isinstance(explanation.base_values, np.ndarray)
                and explanation.base_values.ndim == 2
            ):
                explanation.base_values = (
                    explanation.base_values[:, 1]
                )

        return explanation

    # ---------------------------------------------------------
    # Summary Plot
    # ---------------------------------------------------------

    def summary_plot(
        self,
        max_display: int = 20,
        show: bool = False,
    ) -> plt.Figure:
        """
        Generate SHAP summary plot.
        """

        logger.info("Generating SHAP summary plot...")

        plt.figure(figsize=(12, 8))

        shap.plots.beeswarm(
            self._shap_values(),
            max_display=max_display,
            show=show,
        )

        return plt.gcf()

    # ---------------------------------------------------------
    # Bar Plot
    # ---------------------------------------------------------

    def bar_plot(
        self,
        max_display: int = 20,
        show: bool = False,
    ) -> plt.Figure:
        """
        Generate SHAP bar plot.

        Parameters
        ----------
        max_display:
            Number of displayed features.

        show:
            Display figure.

        Returns
        -------
        matplotlib.figure.Figure
        """

        logger.info("Generating SHAP bar plot...")

        plt.figure(
            figsize=(12, 8),
        )

        shap.plots.bar(
            self._shap_values(),
            max_display=max_display,
            show=show,
        )

        figure = plt.gcf()

        return figure

    # ---------------------------------------------------------
    # Beeswarm Plot
    # ---------------------------------------------------------

    def beeswarm_plot(
        self,
        max_display: int = 20,
        show: bool = False,
    ) -> plt.Figure:
        """
        Generate SHAP beeswarm plot.

        Parameters
        ----------
        max_display:
            Number of displayed features.

        show:
            Display figure.

        Returns
        -------
        matplotlib.figure.Figure
        """

        logger.info("Generating SHAP beeswarm plot...")

        plt.figure(
            figsize=(12, 8),
        )

        shap.plots.beeswarm(
            self._shap_values(),
            max_display=max_display,
            show=show,
        )

        figure = plt.gcf()

        return figure
        # ---------------------------------------------------------

    # Dependence Plot
    # ---------------------------------------------------------

    def dependence_plot(
        self,
        feature: str,
        interaction_feature: str | None = None,
        show: bool = False,
    ) -> plt.Figure:
        """
        Generate SHAP dependence plot.

        Parameters
        ----------
        feature:
            Feature to explain.

        interaction_feature:
            Optional interaction feature.

        show:
            Display figure.

        Returns
        -------
        matplotlib.figure.Figure
        """

        logger.info(
            "Generating dependence plot for '%s'.",
            feature,
        )

        plt.figure(
            figsize=(10, 7),
        )

        shap.dependence_plot(
            feature,
            self._shap_values().values,
            self.explainer.transformed_X,
            interaction_index=interaction_feature,
            feature_names=self.explainer.features,
            show=show,
        )

        return plt.gcf()

    # ---------------------------------------------------------
    # Save Plots
    # ---------------------------------------------------------

    def save_summary_plot(
        self,
        filename: str = "summary_plot.png",
    ) -> Path:
        """
        Save SHAP summary plot.
        """

        figure = self.summary_plot(
            show=False,
        )

        output_path = self.output_dir / filename

        figure.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(figure)

        logger.info(
            "Saved %s",
            output_path,
        )

        return output_path

    def save_bar_plot(
        self,
        filename: str = "bar_plot.png",
    ) -> Path:
        """
        Save SHAP bar plot.
        """

        figure = self.bar_plot(
            show=False,
        )

        output_path = self.output_dir / filename

        figure.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(figure)

        logger.info(
            "Saved %s",
            output_path,
        )

        return output_path

    def save_beeswarm_plot(
        self,
        filename: str = "beeswarm_plot.png",
    ) -> Path:
        """
        Save SHAP beeswarm plot.
        """

        figure = self.beeswarm_plot(
            show=False,
        )

        output_path = self.output_dir / filename

        figure.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(figure)

        logger.info(
            "Saved %s",
            output_path,
        )

        return output_path

    def save_dependence_plot(
        self,
        feature: str,
        interaction_feature: str | None = None,
    ) -> Path:
        """
        Save dependence plot.
        """

        figure = self.dependence_plot(
            feature=feature,
            interaction_feature=interaction_feature,
            show=False,
        )

        output_path = self.output_dir / f"dependence_{feature}.png"

        figure.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(figure)

        logger.info(
            "Saved %s",
            output_path,
        )

        return output_path

    # ---------------------------------------------------------
    # Generate All
    # ---------------------------------------------------------

    def generate_all(self) -> dict[str, Path]:
        """
        Generate all global explanation plots.

        Returns
        -------
        dict[str, Path]
        """

        logger.info("Generating all global explanations...")

        outputs = {
            "summary_plot": self.save_summary_plot(),
            "bar_plot": self.save_bar_plot(),
            "beeswarm_plot": self.save_beeswarm_plot(),
        }

        logger.info("Finished generating global explanations.")

        return outputs

    # ---------------------------------------------------------
    # Summary
    # ---------------------------------------------------------

    def summary(
        self,
    ) -> dict:
        """
        Return metadata describing generated explanations.

        Returns
        -------
        dict
        """

        importance = self.feature_importance.compute_importance()

        return {
            "number_of_features": len(importance),
            "top_feature": importance.iloc[0]["feature"],
            "top_importance": float(importance.iloc[0]["importance"]),
            "plots": [
                "summary_plot",
                "bar_plot",
                "beeswarm_plot",
                "dependence_plot",
            ],
        }
