"""
Enterprise Optuna Report Generator.

This module generates interactive Plotly reports from completed
Optuna studies.

Generated Reports
-----------------
- Optimization History
- Parameter Importance
- Parallel Coordinate Plot
- Slice Plot
- Contour Plot
- Dashboard Summary
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from optuna.visualization import (
    plot_contour,
    plot_optimization_history,
    plot_parallel_coordinate,
    plot_param_importances,
    plot_slice,
)

import optuna
from src.config.settings import OPTUNA_REPORTS_DIR


logger = logging.getLogger(__name__)


class OptimizationReportGenerator:
    """
    Enterprise Optuna report generator.
    """

    def __init__(
        self,
        study: optuna.Study,
        output_dir: str | Path | None = None,
    ) -> None:
        """
        Parameters
        ----------
        study : optuna.Study
            Completed Optuna study.

        output_dir : str | Path | None
            Output directory.
        """

        self.study = study

        self.output_dir = (
            Path(output_dir) if output_dir is not None else OPTUNA_REPORTS_DIR
        )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

    # ==========================================================
    # Internal Helper
    # ==========================================================

    def _save_html(
        self,
        figure,
        filename: str,
    ) -> Path:
        """
        Save Plotly figure.

        Parameters
        ----------
        figure
            Plotly Figure.

        filename : str

        Returns
        -------
        Path
        """

        output_path = self.output_dir / filename

        figure.write_html(
            str(output_path),
            include_plotlyjs="cdn",
        )

        logger.info(
            "Saved report: %s",
            output_path,
        )

        return output_path

    # ==========================================================
    # Individual Reports
    # ==========================================================

    def optimization_history(
        self,
    ) -> Path:
        """
        Generate optimization history report.
        """

        figure = plot_optimization_history(
            self.study,
        )

        return self._save_html(
            figure,
            "optimization_history.html",
        )

    def parameter_importance(
        self,
    ) -> Path | None:
        """
        Generate parameter importance report.
        """

        try:
            figure = plot_param_importances(
                self.study,
            )

            return self._save_html(
                figure,
                "parameter_importance.html",
            )
        except Exception as exc:
            logger.warning("Parameter importance plot skipped: %s", exc)
            return None

    def parallel_coordinate(
        self,
    ) -> Path:
        """
        Generate parallel coordinate plot.
        """

        figure = plot_parallel_coordinate(
            self.study,
        )

        return self._save_html(
            figure,
            "parallel_coordinate.html",
        )

    def contour_plot(
        self,
    ) -> Path:
        """
        Generate contour plot.
        """

        figure = plot_contour(
            self.study,
        )

        return self._save_html(
            figure,
            "contour_plot.html",
        )

    def slice_plot(
        self,
    ) -> Path:
        """
        Generate slice plot.
        """

        figure = plot_slice(
            self.study,
        )

        return self._save_html(
            figure,
            "slice_plot.html",
        )

    # ==========================================================
    # Dashboard
    # ==========================================================

    def dashboard(
        self,
    ) -> Path:
        """
        Generate dashboard summary.

        Returns
        -------
        Path
        """

        output_path = self.output_dir / "optimization_dashboard.json"

        dashboard = {
            "study_name": self.study.study_name,
            "best_trial": self.study.best_trial.number,
            "best_score": float(self.study.best_value),
            "number_of_trials": len(self.study.trials),
            "best_parameters": self.study.best_params,
        }

        with output_path.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                dashboard,
                file,
                indent=4,
            )

        logger.info("Dashboard saved.")

        return output_path

    # ==========================================================
    # Generate All Reports
    # ==========================================================

    def generate_all(
        self,
    ) -> dict[str, Path]:
        """
        Generate every Optuna report.

        Returns
        -------
        dict[str, Path]
        """

        logger.info(
            "=" * 70,
        )

        logger.info(
            "Generating Optuna reports...",
        )

        outputs = {
            "history": self.optimization_history(),
            "importance": self.parameter_importance(),
            "parallel": self.parallel_coordinate(),
            "contour": self.contour_plot(),
            "slice": self.slice_plot(),
            "dashboard": self.dashboard(),
        }

        logger.info(
            "Generated %d reports.",
            len(outputs),
        )

        logger.info(
            "=" * 70,
        )

        return outputs
