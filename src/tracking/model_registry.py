"""
Model Registry
==============

Enterprise MLflow Model Registry utilities.

Responsibilities
----------------
- Register trained models
- Retrieve registered models
- Retrieve latest model versions
- Transition model stages (where supported)
- Set model aliases (MLflow 2.9+)
- Search registered models
"""

from __future__ import annotations

import logging
from typing import Optional

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

logger = logging.getLogger(__name__)


class ModelRegistry:
    """
    Enterprise wrapper around the MLflow Model Registry.

    This class encapsulates common registry operations while providing
    consistent logging and error handling.
    """

    def __init__(
        self,
        client: Optional[MlflowClient] = None,
    ) -> None:
        """
        Initialize the model registry.

        Parameters
        ----------
        client : Optional[MlflowClient], default=None
            Existing MLflow client. If omitted, a new client is created.
        """
        self.client = client or MlflowClient()

        logger.info("ModelRegistry initialized.")

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register_model(
        self,
        model_uri: str,
        model_name: str,
        description: Optional[str] = None,
    ):
        """
        Register a model in the MLflow Model Registry.

        Parameters
        ----------
        model_uri : str
            MLflow model URI.
        model_name : str
            Registered model name.
        description : Optional[str]
            Optional model description.

        Returns
        -------
        ModelVersion
            Registered model version.
        """
        logger.info(
            "Registering model '%s'.",
            model_name,
        )

        try:
            version = self.client.create_model_version(
                name=model_name,
                source=model_uri,
                run_id=None,
                description=description,
            )

            logger.info(
                "Registered model '%s' version %s.",
                model_name,
                version.version,
            )

            return version

        except MlflowException:
            logger.exception(
                "Failed to register model '%s'.",
                model_name,
            )
            raise

    # ------------------------------------------------------------------
    # Registered Model
    # ------------------------------------------------------------------

    def create_registered_model(
        self,
        model_name: str,
        description: Optional[str] = None,
    ) -> None:
        """
        Create a registered model if it does not already exist.

        Parameters
        ----------
        model_name : str
            Model name.
        description : Optional[str]
            Optional description.
        """
        try:
            self.client.get_registered_model(model_name)

            logger.info(
                "Registered model '%s' already exists.",
                model_name,
            )

        except MlflowException:
            logger.info(
                "Creating registered model '%s'.",
                model_name,
            )

            self.client.create_registered_model(
                name=model_name,
                description=description,
            )

    # ------------------------------------------------------------------
    # Lookup
    # ------------------------------------------------------------------

    def get_registered_model(
        self,
        model_name: str,
    ):
        """
        Retrieve a registered model.

        Parameters
        ----------
        model_name : str
            Model name.

        Returns
        -------
        RegisteredModel
        """
        logger.info(
            "Retrieving registered model '%s'.",
            model_name,
        )

        return self.client.get_registered_model(
            model_name,
        )

    def get_latest_version(
        self,
        model_name: str,
    ):
        """
        Retrieve the latest model version.

        Parameters
        ----------
        model_name : str
            Model name.

        Returns
        -------
        Optional[ModelVersion]
            Latest version or None.
        """
        versions = self.client.search_model_versions(
            f"name='{model_name}'"
        )

        if not versions:
            logger.warning(
                "No versions found for '%s'.",
                model_name,
            )
            return None

        latest = max(
            versions,
            key=lambda version: int(version.version),
        )

        logger.info(
            "Latest version of '%s' is %s.",
            model_name,
            latest.version,
        )

        return latest

    # ------------------------------------------------------------------
    # Stage Management
    # ------------------------------------------------------------------

    def transition_stage(
        self,
        model_name: str,
        version: str,
        stage: str,
        archive_existing_versions: bool = True,
    ) -> None:
        """
        Transition a model version to a stage.

        Notes
        -----
        Stage transitions are supported by registry backends that
        implement stages. This method remains available for
        compatibility with existing enterprise deployments.

        Parameters
        ----------
        model_name : str
            Registered model name.
        version : str
            Model version.
        stage : str
            Target stage.
        archive_existing_versions : bool
            Archive existing versions in the same stage.
        """
        logger.info(
            "Transitioning '%s' version %s to '%s'.",
            model_name,
            version,
            stage,
        )

        self.client.transition_model_version_stage(
            name=model_name,
            version=version,
            stage=stage,
            archive_existing_versions=archive_existing_versions,
        )

    # ------------------------------------------------------------------
    # Alias Management
    # ------------------------------------------------------------------

    def set_alias(
        self,
        model_name: str,
        alias: str,
        version: str,
    ) -> None:
        """
        Assign an alias to a model version.

        Parameters
        ----------
        model_name : str
            Registered model name.
        alias : str
            Alias name.
        version : str
            Version number.
        """
        logger.info(
            "Assigning alias '%s' to %s version %s.",
            alias,
            model_name,
            version,
        )

        self.client.set_registered_model_alias(
            name=model_name,
            alias=alias,
            version=version,
        )

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def list_registered_models(
        self,
    ) -> list:
        """
        Retrieve all registered models.

        Returns
        -------
        list
            Registered model objects.
        """
        logger.info(
            "Listing registered models."
        )

        return list(
            self.client.search_registered_models()
        )

    # ------------------------------------------------------------------
    # Deletion
    # ------------------------------------------------------------------

    def delete_model_version(
        self,
        model_name: str,
        version: str,
    ) -> None:
        """
        Delete a model version.

        Parameters
        ----------
        model_name : str
            Registered model name.
        version : str
            Model version.
        """
        logger.warning(
            "Deleting '%s' version %s.",
            model_name,
            version,
        )

        self.client.delete_model_version(
            name=model_name,
            version=version,
        )
        