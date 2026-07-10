"""
General API endpoint tests for SmartFactory AI Platform.

Tests
-----
1. Root endpoint.
2. Swagger documentation.
3. OpenAPI specification.
4. ReDoc documentation.
"""

from __future__ import annotations

from fastapi.testclient import TestClient


class TestAPI:
    """
    Test general API endpoints.
    """

    def test_root_endpoint(
        self,
        client: TestClient,
    ) -> None:
        """
        Root endpoint should return application information.
        """

        response = client.get("/")

        assert response.status_code == 200

        body = response.json()

        assert body["application"] == "SmartFactory AI Platform"
        assert body["status"] == "running"
        assert body["version"] == "1.0.0"

    def test_docs_endpoint(
        self,
        client: TestClient,
    ) -> None:
        """
        Swagger UI should be available.
        """

        response = client.get("/docs")

        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]

    def test_redoc_endpoint(
        self,
        client: TestClient,
    ) -> None:
        """
        ReDoc documentation should be available.
        """

        response = client.get("/redoc")

        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]

    def test_openapi_json(
        self,
        client: TestClient,
    ) -> None:
        """
        OpenAPI specification should be generated.
        """

        response = client.get("/openapi.json")

        assert response.status_code == 200

        schema = response.json()

        assert schema["info"]["title"] == "SmartFactory AI Platform API"
        assert schema["info"]["version"] == "1.0.0"

    def test_openapi_contains_predict(
        self,
        client: TestClient,
    ) -> None:
        """
        Prediction endpoint should exist in OpenAPI.
        """

        response = client.get("/openapi.json")

        schema = response.json()

        assert "/predict" in schema["paths"]

    def test_openapi_contains_health(
        self,
        client: TestClient,
    ) -> None:
        """
        Health endpoint should exist in OpenAPI.
        """

        response = client.get("/openapi.json")

        schema = response.json()

        assert "/health" in schema["paths"]

    def test_openapi_contains_root(
        self,
        client: TestClient,
    ) -> None:
        """
        Root endpoint should exist in OpenAPI.
        """

        response = client.get("/openapi.json")

        schema = response.json()

        assert "/" in schema["paths"]
