"""
Application entry point for the SmartFactory AI Platform.

Run:

    python app.py

or

    uvicorn app:app --reload

The FastAPI application is exposed as `app` for ASGI servers such as
Uvicorn and Gunicorn.
"""

from __future__ import annotations

import logging

import uvicorn

from src.serving.api import app as app  # noqa: F401

logger = logging.getLogger(__name__)


def main() -> None:
    """
    Start the FastAPI application using Uvicorn.
    """

    logger.info(
        "Launching SmartFactory AI Platform API."
    )

    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )


if __name__ == "__main__":
    main()
