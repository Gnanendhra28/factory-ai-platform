"""
Prediction service for the SmartFactory AI Platform.

This module is responsible for:

- Loading the trained model
- Managing inference requests
- Coordinating preprocessing
- Running model predictions
- Applying postprocessing
- Returning standardized responses

The predictor acts as the service layer between the FastAPI routes
and the machine learning model.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict

import joblib

from src.config.settings import MODELS_DIR
from src.serving.postprocess import Postprocessor
from src.serving.preprocess import Preprocessor

logger = logging.getLogger(__name__)


class PredictionService:
    """
    Enterprise prediction service.

    Loads the trained model once and reuses it for every prediction
    request.
    """

    def __init__(
        self,
        model_path: Path | None = None,
    ) -> None:
        """
        Initialize the prediction service.

        Parameters
        ----------
        model_path : Path | None, optional
            Custom model path.
        """

        self.model_path = (
            model_path
            if model_path is not None
            else MODELS_DIR / "best_model.pkl"
        )

        self.model = None

        self.preprocessor = Preprocessor()
        self.postprocessor = Postprocessor()

        logger.info("Prediction service initialized.")

    def load_model(self) -> None:
        """
        Load the trained model from disk.

        Raises
        ------
        FileNotFoundError
            If the model file cannot be found.
        """

        if self.model is not None:
            logger.info("Model already loaded.")
            return

        logger.info("Loading model from %s", self.model_path)

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {self.model_path}"
            )

        self.model = joblib.load(self.model_path)

        logger.info("Model loaded successfully.")

    @property
    def is_loaded(self) -> bool:
        """
        Check whether the model has been loaded.

        Returns
        -------
        bool
        """

        return self.model is not None

    def predict(
        self,
        payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Run inference.

        Parameters
        ----------
        payload : Dict[str, Any]
            Request payload.

        Returns
        -------
        Dict[str, Any]
            Prediction response.
        """

        if self.model is None:
            logger.info(
                "Model not loaded. Loading automatically..."
            )
            self.load_model()

        logger.info("Starting inference request.")

        features = self.preprocessor.transform(payload)
        logger.info("Running model prediction.")

        prediction = self.model.predict(features)

        if hasattr(self.model, "predict_proba"):
            probabilities = self.model.predict_proba(features)
        else:
            logger.warning(
                "Model does not support predict_proba(). "
                "Using deterministic probabilities."
            )

            predicted_class = int(prediction[0])

            if predicted_class == 1:
                probabilities = [[0.0, 1.0]]
            else:
                probabilities = [[1.0, 0.0]]

        if hasattr(self.model, "named_steps") and "model" in self.model.named_steps:
            model_name = self.model.named_steps["model"].__class__.__name__
        else:
            model_name = self.model.__class__.__name__

        response = self.postprocessor.transform(
            prediction=prediction,
            probabilities=probabilities,
            model_name=model_name,
        )

        logger.info("Inference completed successfully.")

        return response

    def health(self) -> Dict[str, Any]:
        """
        Return the health status of the prediction service.

        Returns
        -------
        Dict[str, Any]
            Health information.
        """

        return {
            "status": "healthy",
            "model_loaded": self.is_loaded,
            "model_path": str(self.model_path),
        }