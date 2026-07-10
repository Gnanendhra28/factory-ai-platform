from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.models.preprocessing import build_preprocessor


def train_models(X_train, y_train):

    preprocessor = build_preprocessor(X_train)

    models = {
        "Logistic Regression": Pipeline(
            [
                ("preprocessor", preprocessor),
                (
                    "model",
                    LogisticRegression(
                        max_iter=1000, class_weight="balanced", random_state=42
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("preprocessor", preprocessor),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=300, class_weight="balanced", random_state=42
                    ),
                ),
            ]
        ),
        "XGBoost": Pipeline(
            [
                ("preprocessor", preprocessor),
                (
                    "model",
                    XGBClassifier(
                        n_estimators=300,
                        learning_rate=0.05,
                        max_depth=8,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        eval_metric="logloss",
                        random_state=42,
                    ),
                ),
            ]
        ),
        "LightGBM": Pipeline(
            [
                ("preprocessor", preprocessor),
                (
                    "model",
                    LGBMClassifier(
                        n_estimators=300, learning_rate=0.05, random_state=42
                    ),
                ),
            ]
        ),
    }

    trained_models = {}

    for name, pipeline in models.items():

        print(f"Training {name}...")

        pipeline.fit(X_train, y_train)

        trained_models[name] = pipeline

    return trained_models
