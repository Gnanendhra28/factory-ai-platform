"""
Pytest configuration for SmartFactory AI Platform.

This module provides reusable fixtures for API testing.

Responsibilities
----------------
1. Create FastAPI test client.
2. Load application.
3. Share common fixtures.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import pytest
from fastapi.testclient import TestClient

from app import app
from src.config.settings import MODELS_DIR


# ==========================================================
# FastAPI Client
# ==========================================================

@pytest.fixture(scope="session")
def client() -> TestClient:
    """
    Create a reusable FastAPI TestClient.

    Returns
    -------
    TestClient
    """
    return TestClient(app)


# ==========================================================
# Load Model
# ==========================================================

@pytest.fixture(scope="session")
def model():
    """
    Load the trained production model.

    Returns
    -------
    sklearn.pipeline.Pipeline
    """

    model_path = MODELS_DIR / "best_model.pkl"

    assert model_path.exists(), (
        f"Model not found: {model_path}"
    )

    return joblib.load(model_path)


# ==========================================================
# Sample Prediction Request
# ==========================================================

@pytest.fixture(scope="session")
def sample_request() -> dict:
    """
    Valid prediction payload.

    Returns
    -------
    dict
    """

    return {
        "type": "L",
        "air_temperature_k": 298.1,
        "process_temperature_k": 308.6,
        "rotational_speed_rpm": 1551,
        "torque_nm": 42.8,
        "tool_wear_min": 10,
    }


# ==========================================================
# Invalid Prediction Request
# ==========================================================

@pytest.fixture(scope="session")
def invalid_request() -> dict:
    """
    Invalid payload used for validation tests.
    """

    return {
        "type": "X",
        "air_temperature_k": -100,
        "process_temperature_k": -50,
        "rotational_speed_rpm": -1,
        "torque_nm": -5,
        "tool_wear_min": -10,
    }


# ==========================================================
# Project Root
# ==========================================================

@pytest.fixture(scope="session")
def client():
    """
    Create a reusable FastAPI TestClient.

    Startup and shutdown events are executed automatically.
    """

    with TestClient(app) as client:
        yield client