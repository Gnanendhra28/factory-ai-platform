"""
Local SHAP explanation utilities for SmartFactory AI.

This module generates local (instance-level) explanations
for individual predictions.

Responsibilities
----------------
- Force Plot
- Waterfall Plot
- Decision Plot
- Single prediction explanation

This module intentionally does not compute SHAP values.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import shap

from .shap_explainer import SHAPExplainer

logger = logging.getLogger(__name__)


class LocalExplanationGenerator:
    """
    Generate local SHAP explanations.

    Parameters
    ----------
    explainer:
        Initialized SHAPExplainer.

    output_dir:
        Directory for exported explanations.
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
            "LocalExplanationGenerator initialized."
        )

    # ---------------------------------------------------------
    # Instance Explanation
    # ---------------------------------------------------------

    def explain_instance(
        self,
        index: int,
    ) -> shap.Explanation:
        """
        Return SHAP explanation for one observation.

        Parameters
        ----------
        index:
            Row index.

        Returns
        -------
        shap.Explanation
        """

        logger.info(
            "Generating explanation for instance %d",
            index,
        )

        return self.explainer.explain_instance(
            index,
        )

    # ---------------------------------------------------------
    # Waterfall Plot
    # ---------------------------------------------------------

    def waterfall_plot(
        self,
        index: int,
        max_display: int = 15,
        show: bool = False,
    ) -> plt.Figure:
        """
        Generate SHAP waterfall plot.

        Parameters
        ----------
        index:
            Sample index.

        max_display:
            Maximum displayed features.

        show:
            Display plot immediately.

        Returns
        -------
        matplotlib.figure.Figure
        """

        logger.info(
            "Generating waterfall plot..."
        )

        explanation = self.explain_instance(
            index,
        )

        plt.figure(
            figsize=(10, 7),
        )

        shap.plots.waterfall(
            explanation,
            max_display=max_display,
            show=show,
        )

        figure = plt.gcf()

        return figure

    # ---------------------------------------------------------
    # Force Plot
    # ---------------------------------------------------------

    def force_plot(
        self,
        index: int,
    ) -> Any:
        """
        Generate interactive SHAP force plot.

        Parameters
        ----------
        index:
            Sample index.

        Returns
        -------
        plotly/html object
        """

        logger.info(
            "Generating force plot..."
        )

        explanation = self.explain_instance(
            index,
        )

        return shap.plots.force(
            explanation.base_values,
            explanation.values,
            explanation.data,
            feature_names=self.explainer.features,
            matplotlib=False,
        )
    # ---------------------------------------------------------
    # Decision Plot
    # ---------------------------------------------------------

    def decision_plot(
        self,
        index: int,
        show: bool = False,
    ) -> plt.Figure:
        """
        Generate SHAP decision plot.

        Parameters
        ----------
        index:
            Sample index.

        show:
            Display plot.

        Returns
        -------
        matplotlib.figure.Figure
        """

        logger.info(
            "Generating decision plot..."
        )

        explanation = self.explain_instance(
            index,
        )

        plt.figure(
            figsize=(12, 6),
        )

        shap.decision_plot(
            self.explainer.expected_value,
            explanation.values,
            explanation.data,
            feature_names=self.explainer.features,
            show=show,
        )

        return plt.gcf()

    # ---------------------------------------------------------
    # Save Plots
    # ---------------------------------------------------------

    def save_waterfall_plot(
        self,
        index: int,
        filename: str | None = None,
    ) -> Path:
        """
        Save waterfall plot.

        Returns
        -------
        Path
        """

        if filename is None:

            filename = (
                f"waterfall_{index}.png"
            )

        figure = self.waterfall_plot(
            index=index,
            show=False,
        )

        output_path = (
            self.output_dir /
            filename
        )

        figure.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(figure)

        logger.info(
            "Saved waterfall plot: %s",
            output_path,
        )

        return output_path

    def save_decision_plot(
        self,
        index: int,
        filename: str | None = None,
    ) -> Path:
        """
        Save decision plot.

        Returns
        -------
        Path
        """

        if filename is None:

            filename = (
                f"decision_{index}.png"
            )

        figure = self.decision_plot(
            index=index,
            show=False,
        )

        output_path = (
            self.output_dir /
            filename
        )

        figure.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(figure)

        logger.info(
            "Saved decision plot: %s",
            output_path,
        )

        return output_path

    def save_force_plot(
        self,
        index: int,
        filename: str | None = None,
    ) -> Path:
        """
        Save interactive force plot.

        Returns
        -------
        Path
        """

        if filename is None:

            filename = (
                f"force_{index}.html"
            )

        force = self.force_plot(
            index=index,
        )

        output_path = (
            self.output_dir /
            filename
        )

        shap.save_html(
            str(output_path),
            force,
        )

        logger.info(
            "Saved force plot: %s",
            output_path,
        )

        return output_path

    # ---------------------------------------------------------
    # Convenience
    # ---------------------------------------------------------

    def generate_all(
        self,
        index: int,
    ) -> dict[str, Path]:
        """
        Generate every local explanation.

        Parameters
        ----------
        index:
            Sample index.

        Returns
        -------
        dict[str, Path]
        """

        logger.info(
            "Generating all local explanations..."
        )

        outputs = {

            "waterfall": self.save_waterfall_plot(
                index,
            ),

            "decision": self.save_decision_plot(
                index,
            ),

            "force": self.save_force_plot(
                index,
            ),

        }

        logger.info(
            "Finished generating local explanations."
        )

        return outputs

    # ---------------------------------------------------------
    # Summary
    # ---------------------------------------------------------

    def summary(
        self,
        index: int,
    ) -> dict[str, Any]:
        """
        Return summary for an instance.

        Parameters
        ----------
        index:
            Sample index.

        Returns
        -------
        dict[str, Any]
        """

        prediction = self.explainer.predict(
            self.explainer.X.iloc[[index]]
        )[0]

        probability = self.explainer.predict_proba(
            self.explainer.X.iloc[[index]]
        )[0]

        return {

            "instance": index,

            "prediction": int(prediction),

            "probability": probability.tolist(),

            "expected_value": self.explainer.expected_value,

            "features": self.explainer.features,

        }