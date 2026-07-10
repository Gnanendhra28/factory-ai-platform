"""
Artifact Logger
===============

Enterprise MLflow artifact logging utilities.

Responsibilities
----------------
- Log files
- Log directories
- Log figures
- Log DataFrames
- Log JSON files
- Log text reports
- Log serialized models
"""

from __future__ import annotations

import json
import logging
import tempfile
from pathlib import Path
from typing import Any

import matplotlib.figure
import mlflow
import pandas as pd

logger = logging.getLogger(__name__)


class ArtifactLogger:
    """
    Enterprise MLflow artifact logger.

    Provides reusable methods for logging artifacts generated
    throughout the SmartFactory AI Platform.
    """

    def __init__(self) -> None:
        """Initialize the artifact logger."""
        logger.info("ArtifactLogger initialized.")

    # ------------------------------------------------------------------
    # Generic File Logging
    # ------------------------------------------------------------------

    def log_file(
        self,
        file_path: str | Path,
        artifact_path: str | None = None,
    ) -> None:
        """
        Log a single file.

        Parameters
        ----------
        file_path : str | Path
            File to upload.
        artifact_path : str | None
            Optional destination folder inside MLflow.
        """
        path = Path(file_path)

        if not path.exists():
            logger.warning(
                "Artifact not found: %s",
                path,
            )
            return

        logger.info(
            "Logging artifact: %s",
            path,
        )

        mlflow.log_artifact(
            local_path=str(path),
            artifact_path=artifact_path,
        )

    # ------------------------------------------------------------------
    # Directory Logging
    # ------------------------------------------------------------------

    def log_directory(
        self,
        directory: str | Path,
        artifact_path: str | None = None,
    ) -> None:
        """
        Log an entire directory.

        Parameters
        ----------
        directory : str | Path
            Directory to upload.
        artifact_path : str | None
            Destination folder.
        """
        directory = Path(directory)

        if not directory.exists():
            logger.warning(
                "Directory does not exist: %s",
                directory,
            )
            return

        logger.info(
            "Logging artifact directory: %s",
            directory,
        )

        mlflow.log_artifacts(
            local_dir=str(directory),
            artifact_path=artifact_path,
        )

    # ------------------------------------------------------------------
    # Figure Logging
    # ------------------------------------------------------------------

    def log_figure(
        self,
        figure: matplotlib.figure.Figure,
        artifact_file: str,
    ) -> None:
        """
        Log a matplotlib figure.

        Parameters
        ----------
        figure : Figure
            Matplotlib figure.
        artifact_file : str
            Output filename.
        """
        logger.info(
            "Logging figure '%s'.",
            artifact_file,
        )

        mlflow.log_figure(
            figure=figure,
            artifact_file=artifact_file,
        )

    # ------------------------------------------------------------------
    # DataFrame Logging
    # ------------------------------------------------------------------

    def log_dataframe(
        self,
        dataframe: pd.DataFrame,
        artifact_file: str,
    ) -> None:
        """
        Log a DataFrame as CSV.

        Parameters
        ----------
        dataframe : pd.DataFrame
            DataFrame to upload.
        artifact_file : str
            Artifact filename.
        """
        logger.info(
            "Logging DataFrame '%s'.",
            artifact_file,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = (
                Path(tmp_dir)
                / artifact_file
            )

            dataframe.to_csv(
                output_path,
                index=False,
            )

            mlflow.log_artifact(
                str(output_path),
            )

    # ------------------------------------------------------------------
    # JSON Logging
    # ------------------------------------------------------------------

    def log_json(
        self,
        data: dict[str, Any],
        artifact_file: str,
    ) -> None:
        """
        Log JSON artifact.

        Parameters
        ----------
        data : dict[str, Any]
            Serializable dictionary.
        artifact_file : str
            Output filename.
        """
        logger.info(
            "Logging JSON artifact '%s'.",
            artifact_file,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = (
                Path(tmp_dir)
                / artifact_file
            )

            with output_path.open(
                "w",
                encoding="utf-8",
            ) as file:
                json.dump(
                    data,
                    file,
                    indent=4,
                )

            mlflow.log_artifact(
                str(output_path),
            )

    # ------------------------------------------------------------------
    # Text Logging
    # ------------------------------------------------------------------

    def log_text(
        self,
        text: str,
        artifact_file: str,
    ) -> None:
        """
        Log plain-text artifact.

        Parameters
        ----------
        text : str
            Report contents.
        artifact_file : str
            Artifact filename.
        """
        logger.info(
            "Logging text artifact '%s'.",
            artifact_file,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = (
                Path(tmp_dir)
                / artifact_file
            )

            output_path.write_text(
                text,
                encoding="utf-8",
            )

            mlflow.log_artifact(
                str(output_path),
            )

    # ------------------------------------------------------------------
    # Model Logging
    # ------------------------------------------------------------------

    def log_sklearn_model(
        self,
        model: Any,
        artifact_path: str = "model",
    ) -> None:
        """
        Log a Scikit-Learn compatible model.

        Parameters
        ----------
        model : Any
           Trained model.

        artifact_path : str
            MLflow artifact path.
        """

        logger.info(
            "Logging Scikit-Learn model."
        )

        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path=artifact_path,
            serialization_format="cloudpickle",
        )

    # ------------------------------------------------------------------
    # Bulk Logging
    # ------------------------------------------------------------------

    def log_artifacts(
        self,
        paths: list[str | Path],
        artifact_path: str | None = None,
    ) -> None:
        """
        Log multiple files.

        Parameters
        ----------
        paths : list[str | Path]
            Collection of artifact paths.
        artifact_path : str | None
            Destination folder.
        """
        logger.info(
            "Logging %d artifacts.",
            len(paths),
        )

        for path in paths:
            self.log_file(
                file_path=path,
                artifact_path=artifact_path,
            )