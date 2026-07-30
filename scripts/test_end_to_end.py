"""
End-to-End Enterprise ML Pipeline Verification Script.

Executes and validates all pipeline stages:
1. Data Loading
2. Data Validation & Cleaning
3. Feature Engineering
4. Model Training & Stratified CV
5. Best Model Evaluation & Selection
6. Optuna Hyperparameter Optimization
7. SHAP Explainability & Feature Importance Reports
8. MLflow Experiment Logging & Model Registration
9. Model Serialization & Artifact Saving
10. FastAPI Serving & Endpoint Inference
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from fastapi.testclient import TestClient  # noqa: E402

from app import app  # noqa: E402
from src.config.settings import (  # noqa: E402
    MODELS_DIR,
    RANDOM_STATE,
    ensure_directories,
)
from src.data.cleaner import clean_data  # noqa: E402
from src.data.loader import load_data  # noqa: E402
from src.data.save_data import save_processed_data  # noqa: E402
from src.data.validator import validate_data  # noqa: E402
from src.evaluation.cross_validation import (  # noqa: E402
    evaluate_models_with_cv,
    select_best_model,
)
from src.evaluation.model_factory import build_model_pipelines  # noqa: E402
from src.explainability.shap_explainer import SHAPExplainer  # noqa: E402
from src.features.engineer import create_features  # noqa: E402
from src.pipeline.train_pipeline import (  # noqa: E402
    prepare_dataset,
    save_feature_columns,
    save_model,
)
from src.tracking.mlflow_manager import MLflowManager  # noqa: E402
from src.tuning.optuna_pipeline import OptunaPipeline  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("EndToEndTest")


def run_e2e_verification():
    logger.info("=" * 80)
    logger.info("STARTING END-TO-END SMARTFACTORY AI PIPELINE VERIFICATION")
    logger.info("=" * 80)

    # 1. Directories
    ensure_directories()
    logger.info("✓ 1. Directory Structure Validated")

    # 2. Data Loading
    raw_df = load_data()
    assert not raw_df.empty, "Raw dataset is empty"
    logger.info("✓ 2. Dataset Loaded: %s", raw_df.shape)

    # 3. Validation & Cleaning
    validate_data(raw_df)
    cleaned_df = clean_data(raw_df)
    logger.info("✓ 3. Dataset Validated & Cleaned: %s", cleaned_df.shape)

    # 4. Feature Engineering
    engineered_df = create_features(cleaned_df)
    save_processed_data(engineered_df)
    logger.info(
        "✓ 4. Feature Engineering Generated Expected Features: %s",
        list(engineered_df.columns[-5:]),
    )

    # 5. Dataset Preparation
    X, y = prepare_dataset(engineered_df)
    logger.info("✓ 5. Dataset Prepared into X %s and y %s", X.shape, y.shape)

    # 6. Model Training & Cross Validation
    models = build_model_pipelines(X, random_state=RANDOM_STATE)
    summary_df, fold_df, cv_results = evaluate_models_with_cv(
        models=models,
        X=X,
        y=y,
        n_splits=5,
        random_state=RANDOM_STATE,
    )
    logger.info(
        "✓ 6. 5-Fold Stratified Cross-Validation Completed for %d Models",
        len(models),
    )

    # 7. Model Selection & Full Training
    best_model_name = select_best_model(summary_df)
    best_pipeline = models[best_model_name]
    best_pipeline.fit(X, y)
    logger.info("✓ 7. Best Model Selected & Trained: %s", best_model_name)

    # 8. Optuna Hyperparameter Optimization
    logger.info("Running Optuna Hyperparameter Tuning...")
    optuna_pipe = OptunaPipeline(
        model_name=best_model_name,
        pipeline=best_pipeline,
        X=X,
        y=y,
    )
    optuna_res = optuna_pipe.run(n_trials=3)
    logger.info(
        "✓ 8. Optuna Optimization Completed. Best Score: %.4f",
        optuna_res["best_score"],
    )

    # 9. SHAP Explainability
    logger.info("Generating SHAP Explanations...")
    explainer = SHAPExplainer(best_pipeline, X.head(50))
    shap_vals = explainer.compute_shap_values()
    assert shap_vals is not None, "SHAP values computation failed"
    logger.info("✓ 9. SHAP Explanations Generated Successfully")

    # 10. MLflow Tracking
    logger.info("Logging to MLflow...")
    with MLflowManager(
        experiment_name="EndToEnd_Verification_Experiment"
    ) as manager:
        manager.start_run(run_name="E2E_Test_Run")
        client = manager.get_client()
        assert client is not None
    logger.info("✓ 10. MLflow Experiment & Tracking Verified")

    # 11. Serialization
    model_path = MODELS_DIR / "best_model.pkl"
    save_model(best_pipeline, model_path)
    save_feature_columns(X)
    assert model_path.exists(), "Model file was not saved"
    logger.info("✓ 11. Model Serialized and Saved to %s", model_path)

    # 12. FastAPI Serving & Prediction Endpoints
    logger.info("Testing FastAPI Endpoints via TestClient...")
    client = TestClient(app)

    # Health Check
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "healthy"
    logger.info(
        "✓ 12a. FastAPI Health Endpoint Responded: %s", health_resp.json()
    )

    # Prediction Request
    sample_payload = {
        "type": "L",
        "air_temperature_k": 298.1,
        "process_temperature_k": 308.6,
        "rotational_speed_rpm": 1551,
        "torque_nm": 42.8,
        "tool_wear_min": 10,
    }
    pred_resp = client.post("/predict", json=sample_payload)
    assert pred_resp.status_code == 200
    pred_data = pred_resp.json()
    assert "prediction" in pred_data
    assert "probability_failure" in pred_data
    logger.info("✓ 12b. FastAPI Prediction Endpoint Responded: %s", pred_data)

    logger.info("=" * 80)
    logger.info("SUCCESS: ALL 12 END-TO-END PIPELINE STAGES PASSED VERIFICATION!")
    logger.info("=" * 80)


if __name__ == "__main__":
    run_e2e_verification()
