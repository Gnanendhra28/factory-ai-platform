"""
Tracking Reports
================

Enterprise reporting utilities for MLflow experiment tracking.

Responsibilities
----------------
- Generate experiment summaries
- Export run metadata
- Export metrics
- Export parameters
- Export model information
- Generate Markdown reports
- Generate JSON reports
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
from mlflow import MlflowClient

logger = logging.getLogger(__name__)


class TrackingReport:
    """
    Enterprise MLflow reporting utility.

    Generates human-readable reports from MLflow experiment runs.
    """

    def __init__(
        self,
        client: MlflowClient | None = None,
    ) -> None:
        """
        Initialize the reporting utility.

        Parameters
        ----------
        client : MlflowClient | None
            Existing MLflow client.
        """
        self.client = client or MlflowClient()

        logger.info("TrackingReport initialized.")

    # ------------------------------------------------------------------
    # Experiment Summary
    # ------------------------------------------------------------------

    def experiment_summary(
        self,
        experiment_id: str,
    ) -> pd.DataFrame:
        """
        Return a DataFrame summarizing all runs.

        Parameters
        ----------
        experiment_id : str
            MLflow experiment ID.

        Returns
        -------
        pd.DataFrame
            Summary of experiment runs.
        """
        logger.info(
            "Generating experiment summary."
        )

        runs = self.client.search_runs(
            experiment_ids=[experiment_id],
        )

        records: list[dict[str, Any]] = []

        for run in runs:
            record: dict[str, Any] = {
                "run_id": run.info.run_id,
                "status": run.info.status,
                "start_time": run.info.start_time,
                "end_time": run.info.end_time,
            }

            record.update(run.data.params)
            record.update(run.data.metrics)

            records.append(record)

        return pd.DataFrame(records)

    # ------------------------------------------------------------------
    # CSV Export
    # ------------------------------------------------------------------

    def export_csv(
        self,
        dataframe: pd.DataFrame,
        output_path: str | Path,
    ) -> Path:
        """
        Export a report to CSV.

        Parameters
        ----------
        dataframe : pd.DataFrame
            Report DataFrame.
        output_path : str | Path
            Output file.

        Returns
        -------
        Path
            Saved file path.
        """
        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        dataframe.to_csv(
            output_path,
            index=False,
        )

        logger.info(
            "CSV report saved to %s",
            output_path,
        )

        return output_path

    # ------------------------------------------------------------------
    # JSON Export
    # ------------------------------------------------------------------

    def export_json(
        self,
        dataframe: pd.DataFrame,
        output_path: str | Path,
    ) -> Path:
        """
        Export report as JSON.

        Parameters
        ----------
        dataframe : pd.DataFrame
            Report.
        output_path : str | Path
            Output filename.

        Returns
        -------
        Path
            Saved file.
        """
        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        dataframe.to_json(
            output_path,
            orient="records",
            indent=4,
        )

        logger.info(
            "JSON report saved to %s",
            output_path,
        )

        return output_path

    # ------------------------------------------------------------------
    # Markdown Report
    # ------------------------------------------------------------------

    def export_markdown(
        self,
        dataframe: pd.DataFrame,
        output_path: str | Path,
        title: str = "MLflow Experiment Report",
    ) -> Path:
        """
        Export report to Markdown.

        Parameters
        ----------
        dataframe : pd.DataFrame
            Report.
        output_path : str | Path
            Destination file.
        title : str
            Report title.

        Returns
        -------
        Path
            Saved file.
        """
        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        markdown = [
            f"# {title}",
            "",
            dataframe.to_markdown(index=False),
        ]

        output_path.write_text(
            "\n".join(markdown),
            encoding="utf-8",
        )

        logger.info(
            "Markdown report saved to %s",
            output_path,
        )

        return output_path

    # ------------------------------------------------------------------
    # Full Report
    # ------------------------------------------------------------------

    def generate_report(
        self,
        experiment_id: str,
        output_directory: str | Path,
    ) -> None:
        """
        Generate all tracking reports.

        Parameters
        ----------
        experiment_id : str
            Experiment ID.
        output_directory : str | Path
            Output directory.
        """
        logger.info(
            "Generating MLflow reports."
        )

        output_directory = Path(output_directory)
        output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        summary = self.experiment_summary(
            experiment_id
        )

        self.export_csv(
            summary,
            output_directory / "experiment_summary.csv",
        )

        self.export_json(
            summary,
            output_directory / "experiment_summary.json",
        )

        self.export_markdown(
            summary,
            output_directory / "experiment_summary.md",
        )

        logger.info(
            "MLflow reporting complete."
        )