"""
Model loading tests for SmartFactory AI Platform.

Tests
-----
1. Model file exists.
2. Model loads successfully.
3. Model is a sklearn Pipeline.
4. Model supports predict().
5. Model supports predict_proba().
"""

from __future__ import annotations

import joblib
from sklearn.pipeline import Pipeline

from src.config.settings import MODELS_DIR


class TestModelLoading:
    """
    Test suite for production model loading.
    """

    def test_model_file_exists(
        self,
    ) -> None:
        """
        Verify trained model exists.
        """

        model_path = MODELS_DIR / "best_model.pkl"

        assert model_path.exists()

    def test_model_loads(
        self,
    ) -> None:
        """
        Verify model loads successfully.
        """

        model_path = MODELS_DIR / "best_model.pkl"

        model = joblib.load(model_path)

        assert model is not None

    def test_model_is_pipeline(
        self,
    ) -> None:
        """
        Verify model is a sklearn Pipeline.
        """

        model = joblib.load(
            MODELS_DIR / "best_model.pkl"
        )

        assert isinstance(
            model,
            Pipeline,
        )

    def test_model_predict_method(
        self,
    ) -> None:
        """
        Model must implement predict().
        """

        model = joblib.load(
            MODELS_DIR / "best_model.pkl"
        )

        assert hasattr(
            model,
            "predict",
        )

    def test_model_predict_proba_method(
        self,
    ) -> None:
        """
        Model must implement predict_proba().
        """

        model = joblib.load(
            MODELS_DIR / "best_model.pkl"
        )

        assert hasattr(
            model,
            "predict_proba",
        )