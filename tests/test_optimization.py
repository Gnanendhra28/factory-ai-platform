"""
Unit tests for Optuna hyperparameter optimization.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.evaluation.model_factory import build_model_pipelines
from src.tuning.optuna_pipeline import OptunaPipeline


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


def test_optuna_pipeline_run(sample_training_data, tmp_path, monkeypatch):
    X, y = sample_training_data
    pipelines = build_model_pipelines(X)
    rf_pipeline = pipelines["random_forest"]

    optuna_pipe = OptunaPipeline(
        model_name="random_forest",
        pipeline=rf_pipeline,
        X=X,
        y=y,
    )

    results = optuna_pipe.run(n_trials=2)
    assert "study" in results
    assert "best_score" in results
    assert "best_parameters" in results
    assert results["best_score"] >= 0.0
