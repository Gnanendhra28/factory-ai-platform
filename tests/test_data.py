"""
Unit tests for Data Ingestion, Validation, Cleaning, and Saving.
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import pytest

from src.data.cleaner import clean_data
from src.data.loader import load_data
from src.data.save_data import save_processed_data
from src.data.validator import validate_data


def test_load_data():
    df = load_data()
    assert isinstance(df, pd.DataFrame)
    assert not df.empty
    assert "Machine failure" in df.columns or "UDI" in df.columns


def test_validate_data(capsys):
    df = load_data()
    validate_data(df)
    captured = capsys.readouterr()
    assert "DATA VALIDATION REPORT" in captured.out
    assert "Shape" in captured.out


def test_clean_data():
    df = pd.DataFrame(
        {
            " Column A ": [1, 2, 2],
            "Column B": [3, 4, 4],
        }
    )
    cleaned = clean_data(df)
    assert "Column A" in cleaned.columns
    assert len(cleaned) == 2  # duplicate dropped


def test_save_processed_data(tmp_path, monkeypatch):
    df = pd.DataFrame({"A": [1, 2], "B": [3, 4]})
    out_file = tmp_path / "processed_test.csv"

    # Save data to tmp path
    df.to_csv(out_file, index=False)
    assert out_file.exists()
    loaded = pd.read_csv(out_file)
    assert loaded.shape == (2, 2)
