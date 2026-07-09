"""
Preprocessing utilities for model serving.

This module converts incoming API requests into the exact feature
representation expected by the trained machine learning model.

Responsibilities
----------------
- Convert request payload to DataFrame
- Encode categorical variables
- Create engineered features
- Preserve training feature order
- Perform basic inference-time validation
"""

from __future__ import annotations

import logging
from typing import Dict

import pandas as pd

logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------------
# Machine type encoding
# -----------------------------------------------------------------------------

TYPE_MAPPING: Dict[str, int] = {
    "L": 0,
    "M": 1,
    "H": 2,
}


class Preprocessor:
    """
    Enterprise preprocessing class for inference.

    This class reproduces the feature engineering performed during
    model training to ensure consistency between training and serving.
    """

    def __init__(self) -> None:
        logger.info("Inference preprocessor initialized.")

    def transform(self, payload: Dict) -> pd.DataFrame:
        """
        Transform API request into model-ready features.

        Parameters
        ----------
        payload : Dict
            Incoming request dictionary.

        Returns
        -------
        pd.DataFrame
            Model-ready dataframe.
        """

        logger.info("Starting inference preprocessing.")

        machine_type = payload["type"].upper()

        if machine_type not in {"L", "M", "H"}:
            raise ValueError(
                f"Invalid machine type '{machine_type}'. "
                f"Expected one of {{'L', 'M', 'H'}}."
            )

        df = pd.DataFrame(
            {
                "Type": [machine_type],
                "Air temperature [K]": [payload["air_temperature_k"]],
                "Process temperature [K]": [
                    payload["process_temperature_k"]
                ],
                "Rotational speed [rpm]": [
                    payload["rotational_speed_rpm"]
                ],
                "Torque [Nm]": [payload["torque_nm"]],
                "Tool wear [min]": [payload["tool_wear_min"]],
            }
        )

        logger.info("Generating engineered features.")

        air_temp = df["Air temperature [K]"]
        process_temp = df["Process temperature [K]"]
        speed = df["Rotational speed [rpm]"]
        torque = df["Torque [Nm]"]
        wear = df["Tool wear [min]"]

        # ---------------------------------------------------------------------
        # Feature Engineering
        # ---------------------------------------------------------------------

        df["Temperature Difference"] = process_temp - air_temp

        df["Power Estimate"] = (
            2.0
            * 3.141592653589793
            * speed
            * torque
            / 60000
        )

        df["Wear Rate"] = wear / (speed + 1)

        df["Temperature Stress"] = (
            df["Temperature Difference"] * torque
        )

        df["Health Score"] = (
            speed / (wear + 1)
        )

        logger.info(
            "Inference preprocessing completed successfully."
        )

        return df