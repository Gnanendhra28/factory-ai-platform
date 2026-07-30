"""
Unit tests for Configuration settings.
"""

from __future__ import annotations

from pathlib import Path
from src.config.settings import (
    DATA_DIR,
    MODELS_DIR,
    PROJECT_ROOT,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    REPORTS_DIR,
    TARGET_COLUMN_CANDIDATES,
    ensure_directories,
)


def test_ensure_directories():
    ensure_directories()
    assert DATA_DIR.exists()
    assert RAW_DATA_DIR.exists()
    assert PROCESSED_DATA_DIR.exists()
    assert MODELS_DIR.exists()
    assert REPORTS_DIR.exists()


def test_settings_constants():
    assert isinstance(PROJECT_ROOT, Path)
    assert "Machine failure" in TARGET_COLUMN_CANDIDATES
