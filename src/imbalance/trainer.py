from __future__ import annotations

from typing import Any

from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from .samplers import SamplingStrategyFactory
from .strategy import SamplingStrategy


class ImbalanceTrainer:
    """
    Enterprise trainer responsible for training
    models with different imbalance handling strategies.

    Responsibilities:
    -----------------
    - Apply sampling strategy
    - Apply class weights
    - Train model
    - Return fitted pipeline

    Does NOT:
    ----------
    - Evaluate
    - Save models
    - Generate reports
    """

    def __init__(
        self,
        random_state: int = 42,
    ):

        self.random_state = random_state

    def train(
        self,
        model_pipeline: Pipeline,
        strategy: SamplingStrategy,
        X_train,
        y_train,
    ) -> Pipeline:

        pipeline = clone(model_pipeline)

        configuration = SamplingStrategyFactory.create(
            strategy=strategy,
            random_state=self.random_state,
        )

        preprocessor = pipeline.named_steps["preprocessor"]
        estimator = pipeline.named_steps["model"]

        estimator = self._configure_estimator(
            estimator,
            strategy,
            y_train,
        )

        # --------------------------------------------------------
        # BASELINE / CLASS WEIGHT
        # --------------------------------------------------------

        if configuration.sampler is None:

            training_pipeline = Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    ("model", estimator),
                ]
            )

            training_pipeline.fit(
                X_train,
                y_train,
            )

            return training_pipeline

        # --------------------------------------------------------
        # SMOTE / UNDERSAMPLING
        # --------------------------------------------------------

        training_pipeline = ImbPipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("sampler", configuration.sampler),
                ("model", estimator),
            ]
        )

        training_pipeline.fit(
            X_train,
            y_train,
        )

        return training_pipeline

    def _configure_estimator(
        self,
        estimator: Any,
        strategy: SamplingStrategy,
        y_train,
    ):

        if strategy != SamplingStrategy.CLASS_WEIGHT:
            return estimator

        params = estimator.get_params()

        # Logistic Regression
        if "class_weight" in params:

            estimator.set_params(
                class_weight="balanced"
            )

        # Random Forest

        if "class_weight" in params:

            estimator.set_params(
                class_weight="balanced"
            )

        # LightGBM

        if "class_weight" in params:

            estimator.set_params(
                class_weight="balanced"
            )

        # XGBoost

        if "scale_pos_weight" in params:

            positives = (y_train == 1).sum()
            negatives = (y_train == 0).sum()

            estimator.set_params(
                scale_pos_weight=negatives / positives
            )

        return estimator