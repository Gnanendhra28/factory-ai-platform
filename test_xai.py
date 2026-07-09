"""
Test script for SmartFactory AI Explainability Pipeline.

This script loads the optimized model and processed dataset,
then executes the complete explainability pipeline.

Usage
-----
python test_xai.py
"""

from __future__ import annotations

import joblib
import pandas as pd

from src.config.settings import (
    MODELS_DIR,
    PROCESSED_DATA_DIR,
)
from src.pipeline.train_pipeline import prepare_dataset
from src.explainability.xai_pipeline import (
    ExplainabilityPipeline,
)


def main() -> None:
    """
    Run the explainability pipeline.
    """

    print("=" * 60)
    print("Loading model...")
    print("=" * 60)

    pipeline = joblib.load(
        MODELS_DIR / "best_model.pkl"
    )

    print("Loading dataset...")

    df = pd.read_csv(
        PROCESSED_DATA_DIR / "processed_ai4i.csv"
    )

    X, _ = prepare_dataset(df)

    print("Running Explainability Pipeline...")

    ExplainabilityPipeline(
        pipeline=pipeline,
        X=X,
        sample_index=0,
    ).run()

    print()
    print("=" * 60)
    print("EXPLAINABILITY PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 60)


if __name__ == "__main__":
    main()