"""
Prediction endpoint tests for SmartFactory AI Platform.

Tests
-----
1. Valid prediction request.
2. Response schema.
3. Prediction values.
4. Probability validation.
5. Invalid payload handling.
6. Missing field validation.
"""

from __future__ import annotations

from fastapi.testclient import TestClient


class TestPredictionEndpoint:
    """
    Test suite for the prediction endpoint.
    """

    def test_prediction_success(
        self,
        client: TestClient,
        sample_request: dict,
    ) -> None:
        """
        Valid prediction request.
        """

        response = client.post(
            "/predict",
            json=sample_request,
        )

        assert response.status_code == 200

    def test_prediction_response_schema(
        self,
        client: TestClient,
        sample_request: dict,
    ) -> None:
        """
        Verify response fields.
        """

        response = client.post(
            "/predict",
            json=sample_request,
        )

        body = response.json()

        expected_fields = {
            "prediction",
            "prediction_label",
            "probability_failure",
            "probability_no_failure",
            "model_name",
        }

        assert expected_fields.issubset(body.keys())

    def test_prediction_value(
        self,
        client: TestClient,
        sample_request: dict,
    ) -> None:
        """
        Prediction should be binary.
        """

        response = client.post(
            "/predict",
            json=sample_request,
        )

        prediction = response.json()["prediction"]

        assert prediction in (0, 1)

    def test_prediction_label(
        self,
        client: TestClient,
        sample_request: dict,
    ) -> None:
        """
        Prediction label should be valid.
        """

        response = client.post(
            "/predict",
            json=sample_request,
        )

        label = response.json()["prediction_label"]

        assert label in (
            "Machine Failure",
            "No Machine Failure",
        )

    def test_probability_range(
        self,
        client: TestClient,
        sample_request: dict,
    ) -> None:
        """
        Probabilities should be between 0 and 1.
        """

        response = client.post(
            "/predict",
            json=sample_request,
        )

        body = response.json()

        assert 0.0 <= body["probability_failure"] <= 1.0

        assert (
            0.0
            <= body["probability_no_failure"]
            <= 1.0
        )

    def test_probability_sum(
        self,
        client: TestClient,
        sample_request: dict,
    ) -> None:
        """
        Failure and non-failure probabilities
        should approximately sum to one.
        """

        response = client.post(
            "/predict",
            json=sample_request,
        )

        body = response.json()

        total = (
            body["probability_failure"]
            + body["probability_no_failure"]
        )

        assert abs(total - 1.0) < 1e-6

    def test_invalid_payload(
        self,
        client: TestClient,
        invalid_request: dict,
    ) -> None:
        """
        Invalid values should fail validation.
        """

        response = client.post(
            "/predict",
            json=invalid_request,
        )

        assert response.status_code == 422

    def test_missing_required_field(
        self,
        client: TestClient,
        sample_request: dict,
    ) -> None:
        """
        Missing required field should fail.
        """

        payload = sample_request.copy()

        payload.pop("torque_nm")

        response = client.post(
            "/predict",
            json=payload,
        )

        assert response.status_code == 422