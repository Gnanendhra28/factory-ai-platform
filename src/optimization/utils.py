"""
Utility functions for SmartFactory AI Optuna Optimization.

This module contains reusable helper functions used throughout the
optimization package.

Responsibilities
----------------
1. Convert studies to DataFrames.
2. Save and load studies.
3. Save best parameters.
4. Generate study summaries.
5. Export optimization artifacts.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import optuna
import pandas as pd

from src.config.settings import (
    OPTUNA_REPORTS_DIR,
    OPTUNA_STUDIES_DIR,
)

logger = logging.getLogger(__name__)


# =============================================================================
# Study Conversion
# =============================================================================


def study_to_dataframe(
    study: optuna.Study,
) -> pd.DataFrame:
    """
    Convert an Optuna study to a pandas DataFrame.

    Parameters
    ----------
    study : optuna.Study

    Returns
    -------
    pd.DataFrame
    """

    logger.info(
        "Converting study '%s' to DataFrame.",
        study.study_name,
    )

    return study.trials_dataframe()


# =============================================================================
# Study Persistence
# =============================================================================


def save_study(
    study: optuna.Study,
) -> Path:
    """
    Save an Optuna study.

    Parameters
    ----------
    study : optuna.Study

    Returns
    -------
    Path
    """

    OPTUNA_STUDIES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        OPTUNA_STUDIES_DIR
        / f"{study.study_name}.pkl"
    )

    joblib.dump(
        study,
        output_path,
    )

    logger.info(
        "Saved Optuna study to %s",
        output_path,
    )

    return output_path


def load_study(
    study_path: str | Path,
) -> optuna.Study:
    """
    Load a saved Optuna study.

    Parameters
    ----------
    study_path : str | Path

    Returns
    -------
    optuna.Study
    """

    study_path = Path(study_path)

    logger.info(
        "Loading Optuna study from %s",
        study_path,
    )

    return joblib.load(
        study_path,
    )


# =============================================================================
# Best Parameters
# =============================================================================


def save_best_parameters(
    study: optuna.Study,
) -> Path:
    """
    Save best parameters as JSON.

    Parameters
    ----------
    study : optuna.Study

    Returns
    -------
    Path
    """

    OPTUNA_REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        OPTUNA_REPORTS_DIR
        / f"{study.study_name}_best_parameters.json"
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            study.best_params,
            file,
            indent=4,
        )

    logger.info(
        "Saved best parameters to %s",
        output_path,
    )

    return output_path


# =============================================================================
# Trial Data
# =============================================================================


def save_trials_dataframe(
    study: optuna.Study,
) -> Path:
    """
    Save trial history.

    Parameters
    ----------
    study : optuna.Study

    Returns
    -------
    Path
    """

    OPTUNA_REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        OPTUNA_REPORTS_DIR
        / f"{study.study_name}_trials.csv"
    )

    study_to_dataframe(
        study,
    ).to_csv(
        output_path,
        index=False,
    )

    logger.info(
        "Saved trials DataFrame to %s",
        output_path,
    )

    return output_path


# =============================================================================
# Study Summary
# =============================================================================


def summarize_study(
    study: optuna.Study,
) -> dict[str, Any]:
    """
    Create an optimization summary.

    Parameters
    ----------
    study : optuna.Study

    Returns
    -------
    dict[str, Any]
    """

    summary = {
        "study_name": study.study_name,
        "best_trial": study.best_trial.number,
        "best_score": float(
            study.best_value,
        ),
        "number_of_trials": len(
            study.trials,
        ),
        "best_parameters": study.best_params,
    }

    logger.info(
        "Generated optimization summary."
    )

    return summary


def save_summary(
    study: optuna.Study,
) -> Path:
    """
    Save optimization summary.

    Parameters
    ----------
    study : optuna.Study

    Returns
    -------
    Path
    """

    OPTUNA_REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        OPTUNA_REPORTS_DIR
        / f"{study.study_name}_summary.json"
    )

    summary = summarize_study(
        study,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
        )

    logger.info(
        "Saved optimization summary to %s",
        output_path,
    )

    return output_path


# =============================================================================
# Export All
# =============================================================================


def export_study(
    study: optuna.Study,
) -> dict[str, Path]:
    """
    Export all Optuna artifacts.

    Parameters
    ----------
    study : optuna.Study

    Returns
    -------
    dict[str, Path]
    """

    logger.info(
        "Exporting Optuna artifacts."
    )

    return {
        "study": save_study(study),
        "parameters": save_best_parameters(study),
        "trials": save_trials_dataframe(study),
        "summary": save_summary(study),
    }