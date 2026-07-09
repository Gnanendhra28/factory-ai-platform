"""
Utility functions for the SmartFactory AI Optuna tuning framework.

This module provides reusable helper functions shared across
the tuning package.

Responsibilities
----------------
- Directory management
- JSON serialization
- DataFrame export
- Parameter name cleaning
- Timestamp generation

This module intentionally contains no optimization logic.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd


# ==========================================================
# Directory Utilities
# ==========================================================

def ensure_directory(directory: Path) -> Path:
    """
    Create a directory if it does not already exist.

    Parameters
    ----------
    directory : Path
        Directory path.

    Returns
    -------
    Path
        The created (or existing) directory.
    """

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    return directory


# ==========================================================
# JSON Utilities
# ==========================================================

def save_json(
    data: dict[str, Any],
    output_path: Path,
    indent: int = 4,
) -> None:
    """
    Save a dictionary as JSON.

    Parameters
    ----------
    data : dict
        Data to serialize.

    output_path : Path
        Destination JSON file.

    indent : int
        JSON indentation level.
    """

    ensure_directory(output_path.parent)

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            data,
            file,
            indent=indent,
            sort_keys=True,
        )


def load_json(
    input_path: Path,
) -> dict[str, Any]:
    """
    Load a JSON file.

    Parameters
    ----------
    input_path : Path
        JSON file.

    Returns
    -------
    dict[str, Any]
    """

    with input_path.open(
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(file)


# ==========================================================
# DataFrame Utilities
# ==========================================================

def save_dataframe(
    dataframe: pd.DataFrame,
    output_path: Path,
    index: bool = False,
) -> None:
    """
    Save a DataFrame as CSV.

    Parameters
    ----------
    dataframe : pd.DataFrame

    output_path : Path

    index : bool
    """

    ensure_directory(output_path.parent)

    dataframe.to_csv(
        output_path,
        index=index,
    )


# ==========================================================
# Parameter Utilities
# ==========================================================

def clean_parameter_names(
    parameters: dict[str, Any],
) -> dict[str, Any]:
    """
    Remove Optuna model prefixes.

    Examples
    --------
    rf_max_depth -> max_depth
    xgb_gamma -> gamma
    lgb_num_leaves -> num_leaves
    """

    cleaned: dict[str, Any] = {}

    prefixes = (
        "rf_",
        "xgb_",
        "lgb_",
    )

    for key, value in parameters.items():

        cleaned_key = key

        for prefix in prefixes:

            if cleaned_key.startswith(prefix):

                cleaned_key = cleaned_key[len(prefix):]

                break

        cleaned[cleaned_key] = value

    return cleaned


# ==========================================================
# Time Utilities
# ==========================================================

def current_timestamp() -> str:
    """
    Return current timestamp.

    Returns
    -------
    str

    Example
    -------
    20260709_143015
    """

    return datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )


# ==========================================================
# Study Utilities
# ==========================================================

def study_summary(
    study,
) -> dict[str, Any]:
    """
    Create a lightweight summary of an Optuna study.

    Parameters
    ----------
    study : optuna.study.Study

    Returns
    -------
    dict[str, Any]
    """

    return {

        "study_name": study.study_name,

        "direction": str(
            study.direction,
        ),

        "n_trials": len(
            study.trials,
        ),

        "best_trial": study.best_trial.number,

        "best_value": float(
            study.best_value,
        ),

        "best_parameters": clean_parameter_names(
            study.best_trial.params,
        ),

    }