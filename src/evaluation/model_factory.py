# src/evaluation/model_factory.py
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


try:
    from xgboost import XGBClassifier
except ImportError as exc:  # pragma: no cover
    XGBClassifier = None  # type: ignore[assignment]
    _XGBOOST_IMPORT_ERROR = exc

try:
    from lightgbm import LGBMClassifier
except ImportError as exc:  # pragma: no cover
    LGBMClassifier = None  # type: ignore[assignment]
    _LIGHTGBM_IMPORT_ERROR = exc


def _make_one_hot_encoder() -> OneHotEncoder:
    """
    Create OneHotEncoder in a version-compatible way.

    scikit-learn changed `sparse` -> `sparse_output`.
    """
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # pragma: no cover
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def split_feature_types(X) -> Tuple[List[str], List[str]]:
    """
    Split columns into numeric and categorical groups based on dtype.
    """
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = [c for c in X.columns if c not in numeric_features]
    return numeric_features, categorical_features


def build_preprocessor(X) -> ColumnTransformer:
    """
    Build a robust preprocessing pipeline:
    - numeric: median imputation + standardization
    - categorical: most-frequent imputation + one-hot encoding
    """
    numeric_features, categorical_features = split_feature_types(X)

    transformers = []

    if numeric_features:
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("numeric", numeric_pipeline, numeric_features))

    if categorical_features:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", _make_one_hot_encoder()),
            ]
        )
        transformers.append(("categorical", categorical_pipeline, categorical_features))

    if not transformers:
        raise ValueError("No usable features found in the input DataFrame.")

    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_model_pipelines(X, random_state: int = 42) -> Dict[str, Pipeline]:
    """
    Build model pipelines using a shared preprocessing layer.

    Returns
    -------
    dict[str, Pipeline]
        Model name -> sklearn Pipeline(preprocessor + estimator)
    """
    preprocessor = build_preprocessor(X)

    model_pipelines: Dict[str, Pipeline] = {
        "logistic_regression": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "model",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight=None,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=None,
                        min_samples_split=2,
                        min_samples_leaf=1,
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }

    if XGBClassifier is not None:
        model_pipelines["xgboost"] = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "model",
                    XGBClassifier(
                        n_estimators=300,
                        learning_rate=0.05,
                        max_depth=5,
                        subsample=0.9,
                        colsample_bytree=0.9,
                        reg_alpha=0.0,
                        reg_lambda=1.0,
                        objective="binary:logistic",
                        eval_metric="logloss",
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
    else:  # pragma: no cover
        raise ImportError(
            "xgboost is not installed."
            " Install it or remove XGBoost from the model list."
        ) from _XGBOOST_IMPORT_ERROR

    if LGBMClassifier is not None:
        model_pipelines["lightgbm"] = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "model",
                    LGBMClassifier(
                        n_estimators=300,
                        learning_rate=0.05,
                        max_depth=-1,
                        num_leaves=31,
                        subsample=0.9,
                        colsample_bytree=0.9,
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
    else:  # pragma: no cover
        raise ImportError(
            "lightgbm is not installed."
            " Install it or remove LightGBM from the model list."
        ) from _LIGHTGBM_IMPORT_ERROR

    return model_pipelines
