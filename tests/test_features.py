"""
Unit tests for Feature Engineering.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.features.engineer import create_features


def test_create_features():
    raw_df = pd.DataFrame(
        {
            "Air temperature [K]": [300.0, 301.0],
            "Process temperature [K]": [310.0, 311.0],
            "Rotational speed [rpm]": [1500, 1600],
            "Torque [Nm]": [40.0, 42.0],
            "Tool wear [min]": [10, 20],
        }
    )

    df_feat = create_features(raw_df)

    assert "Temperature Difference" in df_feat.columns
    assert "Power Estimate" in df_feat.columns
    assert "Wear Rate" in df_feat.columns
    assert "Temperature Stress" in df_feat.columns
    assert "Health Score" in df_feat.columns

    # Verify formulas
    assert df_feat.loc[0, "Temperature Difference"] == 10.0
    assert df_feat.loc[0, "Power Estimate"] == 40.0 * 1500
    assert df_feat.loc[0, "Temperature Stress"] == 310.0 * 40.0
    assert 0 <= df_feat.loc[0, "Health Score"] <= 100
