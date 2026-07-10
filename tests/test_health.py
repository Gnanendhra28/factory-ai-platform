"""
Health endpoint tests for SmartFactory AI Platform.

Tests
-----
1. Health endpoint availability.
2. Status code.
3. Response schema.
"""

from __future__ import annotations

from fastapi.testclient import TestClient


class TestHealthEndpoint:
    """
    Test suite for the /health endpoint.
    """

    def test_health_endpoint_exists(
        self,
        client: TestClient,
    ) -> None:
        """
        Verify the endpoint is reachable.
        """

        response = client.get("/health")

        assert response.status_code == 200

    def test_health_response_schema(
        self,
        client: TestClient,
    ) -> None:
        """
        Verify response contains expected fields.
        """

        response = client.get("/health")

        body = response.json()

        assert "status" in body
        assert "model_loaded" in body
        assert "version" in body

    def test_health_status(
        self,
        client: TestClient,
    ) -> None:
        """
        Verify application reports healthy.
        """

        response = client.get("/health")

        body = response.json()

        assert body["status"] == "healthy"

    def test_model_loaded(
        self,
        client: TestClient,
    ) -> None:
        """
        Verify trained model is loaded.
        """

        response = client.get("/health")

        body = response.json()

        assert body["model_loaded"] is True

    def test_version_is_string(
        self,
        client: TestClient,
    ) -> None:
        """
        Version must be a string.
        """

        response = client.get("/health")

        body = response.json()

        assert isinstance(body["version"], str)
