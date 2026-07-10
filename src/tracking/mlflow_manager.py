"""
MLflow Manager
==============

Enterprise MLflow lifecycle management.

Responsibilities
----------------
- Configure MLflow tracking URI
- Configure experiment
- Start experiment runs
- End experiment runs
- Access active runs
- Support local and remote tracking servers

Author
------
SmartFactory AI Platform
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import mlflow
from mlflow.entities import Run
from mlflow.tracking import MlflowClient

logger = logging.getLogger(__name__)


class MLflowManager:
    """
    Enterprise MLflow manager.

    This class centralizes MLflow initialization and run lifecycle
    management for the SmartFactory AI Platform.
    """

    def __init__(
        self,
        experiment_name: str,
        tracking_uri: Optional[str] = None,
        artifact_location: Optional[str] = None,
    ) -> None:
        """
        Initialize the MLflow manager.

        Parameters
        ----------
        experiment_name : str
            Name of the MLflow experiment.
        tracking_uri : Optional[str], default=None
            MLflow tracking server URI. If omitted, a local
            ``mlruns`` directory is used.
        artifact_location : Optional[str], default=None
            Optional artifact storage location.
        """
        self.experiment_name = experiment_name
        self.tracking_uri = tracking_uri
        self.artifact_location = artifact_location

        self.client: Optional[MlflowClient] = None
        self.experiment_id: Optional[str] = None

        self._initialize()

    def _initialize(self) -> None:
        """
        Initialize MLflow configuration.

        Configures the tracking URI, creates or retrieves the
        configured experiment, and initializes the MLflow client.
        """

        logger.info("Initializing MLflow...")

        if self.tracking_uri:

            mlflow.set_tracking_uri(
                self.tracking_uri
            )

            logger.info(
                "Using tracking URI: %s",
                self.tracking_uri,
            )

        else:

            project_root = Path(__file__).resolve().parents[2]

            database_path = (
                project_root / "mlflow.db"
            )

            artifact_path = (
                project_root / "mlruns"
            )

            artifact_path.mkdir(
                parents=True,
                exist_ok=True,
            )

            tracking_uri = (
                f"sqlite:///{database_path}"
            )

            mlflow.set_tracking_uri(
                tracking_uri
            )

            logger.info(
                "Using SQLite tracking database: %s",
                database_path,
            )

            logger.info(
                "Artifact directory: %s",
                artifact_path,
            )

            if self.artifact_location is None:

                self.artifact_location = artifact_path.as_uri()

        experiment = mlflow.get_experiment_by_name(
            self.experiment_name
        )

        if experiment is None:

            logger.info(
                "Creating MLflow experiment '%s'.",
                self.experiment_name,
            )

            self.experiment_id = mlflow.create_experiment(
                name=self.experiment_name,
                artifact_location=self.artifact_location,
            )

        else:

            self.experiment_id = (
                experiment.experiment_id
            )

            logger.info(
                "Using existing experiment '%s' (ID=%s).",
                self.experiment_name,
                self.experiment_id,
            )

        mlflow.set_experiment(
            self.experiment_name
        )

        self.client = MlflowClient()

        logger.info(
            "MLflow initialization complete."
        )

    def start_run(
        self,
        run_name: Optional[str] = None,
    ) -> Run:
        """
        Start a new MLflow run.

        Parameters
        ----------
        run_name : Optional[str], default=None
            Optional display name for the run.

        Returns
        -------
        Run
            Active MLflow run.
        """
        logger.info("Starting MLflow run.")

        run = mlflow.start_run(
            run_name=run_name,
        )

        logger.info(
            "MLflow run started (run_id=%s).",
            run.info.run_id,
        )

        return run

    def end_run(self) -> None:
        """
        End the currently active MLflow run.
        """
        if mlflow.active_run() is not None:
            logger.info("Ending MLflow run.")
            mlflow.end_run()

    def get_active_run(self) -> Optional[Run]:
        """
        Return the active MLflow run.

        Returns
        -------
        Optional[Run]
            Active run if one exists.
        """
        return mlflow.active_run()

    def get_client(self) -> MlflowClient:
        """
        Return the configured MLflow client.

        Returns
        -------
        MlflowClient
            Initialized MLflow client.

        Raises
        ------
        RuntimeError
            If the client has not been initialized.
        """
        if self.client is None:
            raise RuntimeError("MLflow client is not initialized.")

        return self.client

    def get_experiment_id(self) -> str:
        """
        Return the configured experiment ID.

        Returns
        -------
        str
            MLflow experiment ID.

        Raises
        ------
        RuntimeError
            If the experiment has not been initialized.
        """
        if self.experiment_id is None:
            raise RuntimeError("Experiment ID is not initialized.")

        return self.experiment_id

    def __enter__(self) -> "MLflowManager":
        """
        Context manager entry.

        Returns
        -------
        MLflowManager
            Current manager instance.
        """
        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ) -> None:
        """
        Context manager exit.

        Ensures any active MLflow run is closed.
        """
        self.end_run()

        if exc_type is not None:
            logger.exception(
                "MLflow manager exited with an exception.",
                exc_info=(exc_type, exc_value, traceback),
            )