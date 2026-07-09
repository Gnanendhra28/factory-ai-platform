# src/config/settings.py
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = DATA_DIR / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

RANDOM_STATE = 42
N_SPLITS = 5

TARGET_COLUMN_CANDIDATES = [
    "Machine failure",
    "machine_failure",
    "target",
    "label",
    "Failure",
]

ID_COLUMNS = [
    "UDI",
    "Product ID",
    "product_id",
    "id",
]


def ensure_directories() -> None:
    """Create all project directories required by the pipeline."""
    for path in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, REPORTS_DIR]:
        path.mkdir(parents=True, exist_ok=True)