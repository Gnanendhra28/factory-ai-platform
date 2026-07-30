"""
Unit tests for SHAP Explainability module.
"""

from __future__ import annotations

import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from src.evaluation.model_factory import build_model_pipelines
from src.explainability.shap_explainer import SHAPExplainer


@pytest.fixture
def sample_training_data():
    X = pd.DataFrame(
        {
            "Type": ["L", "M", "H", "L", "M"] * 10,
            "Air temperature [K]": [298.1, 298.2, 298.3, 298.4, 298.5] * 10,
            "Process temperature [K]": [308.6, 308.7, 308.8, 308.9, 309.0] * 10,
            "Rotational speed [rpm]": [1551, 1500, 1400, 1600, 1550] * 10,
            "Torque [Nm]": [42.8, 40.0, 50.0, 35.0, 45.0] * 10,
            "Tool wear [min]": [10, 20, 30, 40, 50] * 10,
        }
    )
    y = pd.Series([0, 0, 1, 0, 1] * 10)
    return X, y


def test_shap_explainer_random_forest(sample_training_data):
    X, y = sample_training_data
    pipelines = build_model_pipelines(X)
    rf_pipeline = pipelines["random_forest"]
    rf_pipeline.fit(X, y)

    explainer = SHAPExplainer(rf_pipeline, X)
    assert explainer.estimator_name == "RandomForestClassifier"
    assert explainer.number_of_features > 0
    assert len(explainer.features) > 0

    shap_vals = explainer.compute_shap_values()
    assert shap_vals is not None


def test_shap_explainer_logistic_regression(sample_training_data):
    X, y = sample_training_data
    pipelines = build_model_pipelines(X)
    lr_pipeline = pipelines["logistic_regression"]
    lr_pipeline.fit(X, y)

    explainer = SHAPExplainer(lr_pipeline, X)
    assert explainer.estimator_name == "LogisticRegression"
    shap_vals = explainer.compute_shap_values()
    assert shap_vals is not None
