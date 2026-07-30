"""
FastAPI application for the SmartFactory AI Platform.

This module defines the REST API used for serving machine learning
predictions. It provides:

- Root endpoint
- Health endpoint
- Prediction endpoint
- OpenAPI documentation
- Centralized exception handling
"""

from __future__ import annotations

import logging

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, status
from fastapi.responses import JSONResponse

from src.serving.predictor import PredictionService
from src.serving.schemas import (
    ErrorResponse,
    HealthResponse,
    PredictionRequest,
    PredictionResponse,
)


logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------
# Prediction Service & Lifespan Handler
# ---------------------------------------------------------------------

prediction_service = PredictionService()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Initialize application resources during startup.
    """

    logger.info("Starting SmartFactory API.")

    try:
        prediction_service.load_model()
        logger.info("Prediction model loaded successfully.")
    except Exception as exc:
        logger.exception("Failed to load prediction model.")

    yield

    logger.info("Shutting down SmartFactory API.")


# ---------------------------------------------------------------------
# FastAPI Application
# ---------------------------------------------------------------------

app = FastAPI(
    title="SmartFactory AI Platform API",
    description="""
Enterprise-grade Machine Failure Prediction API.

Features
--------
- Machine failure prediction
- Prediction probabilities
- Health monitoring
- Automatic OpenAPI documentation
- Enterprise architecture
""",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------
# Root Endpoint
# ---------------------------------------------------------------------


@app.get(
    "/",
    tags=["General"],
)
def root() -> dict:
    """
    Root endpoint.
    """

    return {
        "application": "SmartFactory AI Platform",
        "version": "1.0.0",
        "status": "running",
        "docs": "/docs",
    }


# ---------------------------------------------------------------------
# Health Endpoint
# ---------------------------------------------------------------------


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Monitoring"],
)
def health() -> HealthResponse:
    """
    Health check endpoint.
    """

    health_status = prediction_service.health()

    return HealthResponse(
        status=health_status["status"],
        model_loaded=health_status["model_loaded"],
        version="1.0.0",
    )


# ---------------------------------------------------------------------
# Prediction Endpoint
# ---------------------------------------------------------------------


@app.post(
    "/predict",
    response_model=PredictionResponse,
    responses={
        400: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
    tags=["Prediction"],
    summary="Predict Machine Failure",
    description=(
        "Predict whether a machine is likely to fail based on "
        "its operating parameters."
    ),
)
def predict(request: PredictionRequest) -> PredictionResponse:
    """
    Predict machine failure.

    Parameters
    ----------
    request : PredictionRequest
        Validated request payload.

    Returns
    -------
    PredictionResponse
        Prediction result with probabilities.
    """

    logger.info("Received prediction request.")

    try:
        response = prediction_service.predict(payload=request.model_dump())

        logger.info("Prediction completed successfully.")

        return PredictionResponse(**response)

    except ValueError as exc:
        logger.warning("Validation error: %s", exc)

        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        logger.exception("Unexpected prediction error.")

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error during prediction.",
        ) from exc


# ---------------------------------------------------------------------
# Global Exception Handlers
# ---------------------------------------------------------------------


@app.exception_handler(HTTPException)
async def http_exception_handler(
    request,
    exc: HTTPException,
) -> JSONResponse:
    """
    Handle HTTP exceptions with a standardized response.

    Parameters
    ----------
    request
        Incoming FastAPI request.

    exc : HTTPException
        Raised HTTP exception.

    Returns
    -------
    JSONResponse
        Standardized error response.
    """

    return JSONResponse(
        status_code=exc.status_code,
        content={
            "detail": exc.detail,
        },
    )


@app.exception_handler(Exception)
async def general_exception_handler(
    request,
    exc: Exception,
) -> JSONResponse:
    """
    Handle unexpected exceptions.

    Parameters
    ----------
    request
        Incoming FastAPI request.

    exc : Exception
        Unexpected exception.

    Returns
    -------
    JSONResponse
        Generic error response.
    """

    logger.exception("Unhandled application exception.")

    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "An unexpected internal error occurred."},
    )
