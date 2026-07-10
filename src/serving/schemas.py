"""
Pydantic schemas for the SmartFactory AI Platform API.

This module defines request and response models used by the FastAPI
application. These schemas provide:

- Input validation
- Automatic Swagger documentation
- Type safety
- Structured API responses
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class PredictionRequest(BaseModel):
    """
    Input schema for machine failure prediction.
    """

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "type": "L",
                "air_temperature_k": 298.1,
                "process_temperature_k": 308.6,
                "rotational_speed_rpm": 1551,
                "torque_nm": 42.8,
                "tool_wear_min": 10,
            }
        },
    )

    type: str = Field(
        ...,
        min_length=1,
        max_length=1,
        description="Machine type (L, M, H)",
        examples=["L"],
    )

    air_temperature_k: float = Field(
        ...,
        ge=250,
        le=400,
        description="Air temperature in Kelvin",
    )

    process_temperature_k: float = Field(
        ...,
        ge=250,
        le=450,
        description="Process temperature in Kelvin",
    )

    rotational_speed_rpm: float = Field(
        ...,
        ge=0,
        le=5000,
        description="Rotational speed (RPM)",
    )

    torque_nm: float = Field(
        ...,
        ge=0,
        le=500,
        description="Torque (Nm)",
    )

    tool_wear_min: float = Field(
        ...,
        ge=0,
        le=1000,
        description="Tool wear (minutes)",
    )


class PredictionResponse(BaseModel):
    """
    Prediction response returned by the API.
    """

    prediction: int = Field(
        ...,
        description="Predicted machine failure class",
    )

    prediction_label: str = Field(
        ...,
        description="Human-readable prediction label",
    )

    probability_failure: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Probability of machine failure",
    )

    probability_no_failure: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Probability of no machine failure",
    )

    model_name: Optional[str] = Field(
        default=None,
        description="Model used for prediction",
    )


class HealthResponse(BaseModel):
    """
    Health check response.
    """

    status: str = Field(
        ...,
        description="Application health status",
        examples=["healthy"],
    )

    model_loaded: bool = Field(
        ...,
        description="Whether the ML model is loaded",
    )

    version: str = Field(
        ...,
        description="API version",
        examples=["1.0.0"],
    )


class ErrorResponse(BaseModel):
    """
    Standard API error response.
    """

    detail: str = Field(
        ...,
        description="Error message",
    )
