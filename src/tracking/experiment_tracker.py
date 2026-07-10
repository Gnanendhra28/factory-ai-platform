"""
Experiment Tracker
==================

Enterprise experiment tracking utilities built on top of MLflow.

Responsibilities
----------------
- Start experiment runs
- End experiment runs
- Log experiment tags
- Log dataset metadata
- Log source information
- Manage nested runs
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Any, Dict, Generator, Optional

import mlflow

logger = logging.getLogger(__name__)


class ExperimentTracker:
    """
    Enterprise MLflow experiment tracker.

    Provides convenience methods for managing MLflow experiment runs
    and associated metadata.
    """

    def __init__(self) -> None:
        """Initialize the experiment tracker."""
        logger.info("ExperimentTracker initialized.")

    @contextmanager
    def run(
        self,
        run_name: Optional[str] = None,
        nested: bool = False,
    ) -> Generator[mlflow.ActiveRun, None, None]:
        """
        Context manager for an MLflow run.

        Parameters
        ----------
        run_name : Optional[str], default=None
            Name displayed in the MLflow UI.
        nested : bool, default=False
            Whether to create a nested run.

        Yields
        ------
        mlflow.ActiveRun
            Active MLflow run.
        """
        logger.info(
            "Starting MLflow run (name=%s, nested=%s).",
            run_name,
            nested,
        )

        run = mlflow.start_run(
            run_name=run_name,
            nested=nested,
        )

        try:
            yield run

        finally:
            logger.info(
                "Ending MLflow run (%s).",
                run.info.run_id,
            )
            mlflow.end_run()

    def set_tag(
        self,
        key: str,
        value: Any,
    ) -> None:
        """
        Log a single MLflow tag.

        Parameters
        ----------
        key : str
            Tag name.
        value : Any
            Tag value.
        """
        logger.debug(
            "Logging tag '%s'='%s'.",
            key,
            value,
        )

        mlflow.set_tag(key, value)

    def set_tags(
        self,
        tags: Dict[str, Any],
    ) -> None:
        """
        Log multiple MLflow tags.

        Parameters
        ----------
        tags : Dict[str, Any]
            Dictionary of tags.
        """
        if not tags:
            return

        logger.info(
            "Logging %d MLflow tags.",
            len(tags),
        )

        mlflow.set_tags(tags)

    def log_dataset(
        self,
        dataset_name: str,
        version: str,
        rows: int,
        columns: int,
    ) -> None:
        """
        Log dataset metadata.

        Parameters
        ----------
        dataset_name : str
            Dataset name.
        version : str
            Dataset version.
        rows : int
            Number of rows.
        columns : int
            Number of columns.
        """
        logger.info(
            "Logging dataset metadata."
        )

        tags = {
            "dataset.name": dataset_name,
            "dataset.version": version,
            "dataset.rows": rows,
            "dataset.columns": columns,
        }

        self.set_tags(tags)

    def log_source(
        self,
        source: str,
        pipeline: str,
        stage: str,
    ) -> None:
        """
        Log pipeline source information.

        Parameters
        ----------
        source : str
            Source identifier.
        pipeline : str
            Pipeline name.
        stage : str
            Pipeline stage.
        """
        logger.info(
            "Logging pipeline source metadata."
        )

        tags = {
            "source": source,
            "pipeline": pipeline,
            "stage": stage,
        }

        self.set_tags(tags)

    def log_git_commit(
        self,
        commit_hash: str,
    ) -> None:
        """
        Log Git commit hash.

        Parameters
        ----------
        commit_hash : str
            Current Git commit SHA.
        """
        logger.info(
            "Logging Git commit hash."
        )

        self.set_tag(
            "git.commit",
            commit_hash,
        )

    def log_user(
        self,
        username: str,
    ) -> None:
        """
        Log user information.

        Parameters
        ----------
        username : str
            Username executing the experiment.
        """
        logger.info(
            "Logging experiment user."
        )

        self.set_tag(
            "user",
            username,
        )

    def log_environment(
        self,
        environment: str,
    ) -> None:
        """
        Log deployment environment.

        Parameters
        ----------
        environment : str
            Environment name (development, staging, production).
        """
        logger.info(
            "Logging execution environment."
        )

        self.set_tag(
            "environment",
            environment,
        )

    def get_run_id(self) -> Optional[str]:
        """
        Return the active run ID.

        Returns
        -------
        Optional[str]
            Active run ID if available.
        """
        active_run = mlflow.active_run()

        if active_run is None:
            return None

        return active_run.info.run_id

    def is_active(self) -> bool:
        """
        Determine whether an MLflow run is active.

        Returns
        -------
        bool
            True if a run is active.
        """
        return mlflow.active_run() is not None

    def end_run(self) -> None:
        """
        End the current active run.
        """
        if mlflow.active_run() is not None:
            logger.info("Ending active MLflow run.")
            mlflow.end_run()