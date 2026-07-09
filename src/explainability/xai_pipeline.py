"""
Enterprise Explainability Pipeline for SmartFactory AI.

This module orchestrates the complete explainability workflow.

Responsibilities
----------------
1. Create SHAP explainer.
2. Compute feature importance.
3. Generate global explanations.
4. Generate local explanations.
5. Generate explainability reports.

This module contains orchestration logic only.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.pipeline import Pipeline

from src.config.settings import REPORTS_DIR

from .feature_importance import FeatureImportanceAnalyzer
from .global_explanations import GlobalExplanationGenerator
from .local_explanations import LocalExplanationGenerator
from .reports import ExplainabilityReportGenerator
from .shap_explainer import SHAPExplainer

logger = logging.getLogger(__name__)


class ExplainabilityPipeline:
    """
    High-level orchestrator for explainability.

    Parameters
    ----------
    pipeline:
        Trained sklearn pipeline.

    X:
        Feature dataframe.

    sample_index:
        Row used for local explanations.
    """

    def __init__(
        self,
        pipeline: Pipeline,
        X: pd.DataFrame,
        sample_index: int = 0,
    ) -> None:

        self.pipeline = pipeline

        self.X = X

        self.sample_index = sample_index

        self.output_dir = (
            REPORTS_DIR /
            "explainability"
        )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self._validate_inputs()

    # ---------------------------------------------------------
    # Validation
    # ---------------------------------------------------------

    def _validate_inputs(
        self,
    ) -> None:
        """
        Validate pipeline inputs.
        """

        if self.X.empty:

            raise ValueError(
                "Feature dataframe is empty."
            )

        if not isinstance(
            self.pipeline,
            Pipeline,
        ):

            raise TypeError(
                "pipeline must be a sklearn Pipeline."
            )

        if not (
            0 <= self.sample_index < len(self.X)
        ):

            raise IndexError(
                "sample_index is out of bounds."
            )

    # ---------------------------------------------------------
    # Public API
    # ---------------------------------------------------------

    def run(
        self,
    ) -> dict[str, Any]:
        """
        Execute the complete explainability workflow.

        Workflow
        --------
        1. SHAP Explainer
        2. Feature Importance
        3. Global Explanations
        4. Local Explanations
        5. Report Generation
        """

        logger.info(
            "=" * 70
        )

        logger.info(
            "Starting Explainability Pipeline"
        )

        logger.info(
            "=" * 70
        )

        try:
            shap_explainer = SHAPExplainer(
            pipeline=self.pipeline,
            X=self.X,
        )

            feature_importance = (
                FeatureImportanceAnalyzer(
                    explainer=shap_explainer,
                    output_dir=self.output_dir,
                )
            )

            global_explanations = (
                GlobalExplanationGenerator(
                    explainer=shap_explainer,
                    feature_importance=feature_importance,
                    output_dir=self.output_dir,
                )
            )

            local_explanations = (
                LocalExplanationGenerator(
                    explainer=shap_explainer,
                    output_dir=self.output_dir,
                )
            )

            report_generator = (
                ExplainabilityReportGenerator(
                    feature_importance=feature_importance,
                    global_explanations=global_explanations,
                    local_explanations=local_explanations,
                    output_dir=self.output_dir,
                )
            )

            logger.info(
                "Generating explainability reports..."
            )

            report_generator.generate_all(
                sample_index=self.sample_index,
            )

            logger.info(
                "Explainability pipeline completed successfully."
            )

            return {

                "explainer": shap_explainer,

                "feature_importance":
                    feature_importance,

                "global_explanations":
                    global_explanations,

                "local_explanations":
                    local_explanations,

                "report_directory":
                    self.output_dir,

                "summary":
                    feature_importance.summary(),

            }

        except Exception:

            logger.exception(
                "Explainability pipeline failed."
            )

            raise