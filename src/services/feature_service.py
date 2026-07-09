"""
Feature Engineering Service

Responsible for transforming raw machine sensor data
into engineered features required by the ML model.
"""

import pandas as pd

from src.features.engineer import create_features


class FeatureService:
    """
    Service responsible for feature engineering.
    """

    @staticmethod
    def transform(df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply feature engineering.

        Parameters
        ----------
        df : pd.DataFrame
            Raw machine sensor data.

        Returns
        -------
        pd.DataFrame
            DataFrame with engineered features.
        """

        df = create_features(df)

        return df
    