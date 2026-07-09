"""
Reporting utilities for Optuna Hyperparameter Optimization.

This module generates reports after an Optuna study has finished.

Generated Artifacts
-------------------
• HTML visualizations
• PNG visualizations
• Trials CSV
• Study statistics JSON
• Best parameters JSON

This module intentionally contains no optimization logic.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import optuna
import pandas as pd

from optuna.visualization import (
    plot_contour,
    plot_optimization_history,
    plot_parallel_coordinate,
    plot_param_importances,
    plot_slice,
)

logger = logging.getLogger(__name__)


class OptunaReportGenerator:
    """
    Generate Optuna reports.

    Parameters
    ----------
    study:
        Completed Optuna study.

    output_dir:
        Directory where reports will be saved.

    model_name:
        Name of optimized model.
    """

    def __init__(
        self,
        study: optuna.study.Study,
        output_dir: Path,
        model_name: str,
    ) -> None:

        self.study = study

        self.output_dir = output_dir

        self.model_name = model_name

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

    # ---------------------------------------------------------
    # Public API
    # ---------------------------------------------------------

    def generate_all(self) -> None:
        """
        Generate every available report.
        """

        logger.info(
            "Generating Optuna reports for '%s'.",
            self.model_name,
        )

        self.generate_html_reports()

        self.save_trials_csv()

        self.save_best_parameters()

        self.save_statistics()

        logger.info(
            "Finished generating reports."
        )

    # ---------------------------------------------------------
    # HTML Reports
    # ---------------------------------------------------------

    def generate_html_reports(self) -> None:
        """
        Generate all interactive HTML reports.
        """

        logger.info(
            "Generating HTML reports..."
        )

        plots = {

            "optimization_history.html":
                plot_optimization_history(
                    self.study
                ),

            "parameter_importance.html":
                plot_param_importances(
                    self.study
                ),

            "slice.html":
                plot_slice(
                    self.study
                ),

            "parallel_coordinate.html":
                plot_parallel_coordinate(
                    self.study
                ),

        }

        try:

            plots["contour.html"] = plot_contour(
                self.study
            )

        except Exception:

            logger.warning(
                "Contour plot skipped."
            )

        for filename, figure in plots.items():

            self._save_html(
                figure,
                filename,
            )

    # ---------------------------------------------------------
    # Helper
    # ---------------------------------------------------------

    def _save_html(
        self,
        figure: Any,
        filename: str,
    ) -> None:
        """
        Save Plotly figure to HTML.
        """

        output_path = self.output_dir / filename

        figure.write_html(
            str(output_path),
            include_plotlyjs="cdn",
        )

        logger.info(
            "Saved %s",
            output_path.name,
        )
    # ---------------------------------------------------------
    # CSV Export
    # ---------------------------------------------------------

    def save_trials_csv(self) -> None:
        """
        Export all Optuna trials to CSV.
        """

        logger.info(
            "Saving trial history..."
        )

        dataframe = self.study.trials_dataframe()

        output_path = self.output_dir / "trials.csv"

        dataframe.to_csv(
            output_path,
            index=False,
        )

        logger.info(
            "Saved %s",
            output_path.name,
        )

    # ---------------------------------------------------------
    # Best Parameters
    # ---------------------------------------------------------

    def save_best_parameters(self) -> None:
        """
        Save the best trial parameters to JSON.
        """

        logger.info(
            "Saving best parameters..."
        )

        cleaned = self._clean_parameters(
            self.study.best_trial.params
        )

        output_path = (
            self.output_dir /
            "best_parameters.json"
        )

        with open(
            output_path,
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                cleaned,
                file,
                indent=4,
                sort_keys=True,
            )

        logger.info(
            "Saved %s",
            output_path.name,
        )

    # ---------------------------------------------------------
    # Study Statistics
    # ---------------------------------------------------------

    def save_statistics(self) -> None:
        """
        Save study summary statistics.
        """

        logger.info(
            "Saving study statistics..."
        )

        completed_trials = len(
            [
                trial
                for trial in self.study.trials
                if trial.state == optuna.trial.TrialState.COMPLETE
            ]
        )

        pruned_trials = len(
            [
                trial
                for trial in self.study.trials
                if trial.state == optuna.trial.TrialState.PRUNED
            ]
        )

        failed_trials = len(
            [
                trial
                for trial in self.study.trials
                if trial.state == optuna.trial.TrialState.FAIL
            ]
        )

        statistics = {

            "model_name": self.model_name,

            "study_name": self.study.study_name,

            "direction": str(
                self.study.direction
            ),

            "number_of_trials": len(
                self.study.trials
            ),

            "completed_trials": completed_trials,

            "pruned_trials": pruned_trials,

            "failed_trials": failed_trials,

            "best_trial": self.study.best_trial.number,

            "best_value": float(
                self.study.best_value
            ),

            "best_parameters": self._clean_parameters(
                self.study.best_trial.params
            ),

        }

        output_path = (
            self.output_dir /
            "study_statistics.json"
        )

        with open(
            output_path,
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                statistics,
                file,
                indent=4,
                sort_keys=True,
            )

        logger.info(
            "Saved %s",
            output_path.name,
        )

    # ---------------------------------------------------------
    # Utilities
    # ---------------------------------------------------------

    @staticmethod
    def _clean_parameters(
        params: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Remove model prefixes from Optuna parameters.

        Example
        -------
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

        for key, value in params.items():

            new_key = key

            for prefix in prefixes:

                if new_key.startswith(prefix):

                    new_key = new_key[
                        len(prefix):
                    ]

                    break

            cleaned[new_key] = value

        return cleaned