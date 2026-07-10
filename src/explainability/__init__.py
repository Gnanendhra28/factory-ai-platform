"""
Explainability package for SmartFactory AI.

This package provides model explainability using SHAP,
including global and local explanations, feature importance,
report generation, and an end-to-end explainability pipeline.
"""

from .feature_importance import FeatureImportanceAnalyzer
from .global_explanations import GlobalExplanationGenerator
from .local_explanations import LocalExplanationGenerator
from .reports import ExplainabilityReportGenerator
from .shap_explainer import SHAPExplainer
from .xai_pipeline import ExplainabilityPipeline


__all__ = [
    "SHAPExplainer",
    "FeatureImportanceAnalyzer",
    "GlobalExplanationGenerator",
    "LocalExplanationGenerator",
    "ExplainabilityReportGenerator",
    "ExplainabilityPipeline",
]
