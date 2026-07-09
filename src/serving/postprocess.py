"""
Postprocessing utilities for model serving.

This module converts raw model outputs into standardized API responses.

Responsibilities
----------------
- Convert prediction to native Python types
- Extract prediction probabilities
- Generate human-readable prediction labels
- Build response payloads
"""

from __future__ import annotations

import logging
from typing import Any, Dict

import numpy as np

logger = logging.getLogger(__name__)


class Postprocessor:
    """
    Enterprise postprocessor for model inference.

    This class transforms raw outputs from a trained machine learning
    model into a structured API response.
    """

    FAILURE_LABEL = "Machine Failure"
    NO_FAILURE_LABEL = "No Machine Failure"

    def __init__(self) -> None:
        logger.info("Inference postprocessor initialized.")

    def transform(
        self,
        prediction: np.ndarray,
        probabilities: np.ndarray,
        model_name: str,
    ) -> Dict[str, Any]:
        """
        Convert raw model outputs into an API-friendly response.

        Parameters
        ----------
        prediction : np.ndarray
            Output from model.predict().

        probabilities : np.ndarray
            Output from model.predict_proba().

        model_name : str
            Name of the loaded model.

        Returns
        -------
        Dict[str, Any]
            Structured prediction response.
        """

        logger.info("Starting prediction postprocessing.")

        predicted_class = int(prediction[0])

        probability_no_failure = float(probabilities[0][0])
        probability_failure = float(probabilities[0][1])

        prediction_label = (
            self.FAILURE_LABEL
            if predicted_class == 1
            else self.NO_FAILURE_LABEL
        )

        response = {
            "prediction": predicted_class,
            "prediction_label": prediction_label,
            "probability_failure": round(
                probability_failure,
                6,
            ),
            "probability_no_failure": round(
                probability_no_failure,
                6,
            ),
            "model_name": model_name,
        }

        logger.info(
            "Prediction postprocessing completed successfully."
        )

        return response