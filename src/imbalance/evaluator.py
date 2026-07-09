# src/imbalance/evaluator.py

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from .trainer import ImbalanceTrainer
from .strategy import SamplingStrategy


@dataclass
class ExperimentResult:
    """
    Stores the evaluation result of one
    model + sampling strategy.
    """

    model_name: str
    strategy: str

    mean_accuracy: float
    mean_balanced_accuracy: float
    mean_precision: float
    mean_recall: float
    mean_f1: float
    mean_roc_auc: float

    std_accuracy: float
    std_balanced_accuracy: float
    std_precision: float
    std_recall: float
    std_f1: float
    std_roc_auc: float


class ImbalanceEvaluator:
    """
    Evaluates every model under different
    imbalance handling strategies using
    Stratified KFold Cross Validation.
    """

    def __init__(
        self,
        n_splits: int = 5,
        random_state: int = 42,
    ):

        self.n_splits = n_splits
        self.random_state = random_state

        self.cv = StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=random_state,
        )

        self.trainer = ImbalanceTrainer(
            random_state=random_state,
        )

    def evaluate(
        self,
        models: Dict,
        X: pd.DataFrame,
        y: pd.Series,
    ) -> pd.DataFrame:

        experiments = []

        for model_name, pipeline in models.items():

            print(f"\nEvaluating {model_name}")

            for strategy in SamplingStrategy:

                print(f"   Strategy : {strategy.value}")

                result = self._evaluate_single_strategy(
                    model_name=model_name,
                    pipeline=pipeline,
                    strategy=strategy,
                    X=X,
                    y=y,
                )

                experiments.append(result)

        return pd.DataFrame(
            [vars(exp) for exp in experiments]
        )

    def _evaluate_single_strategy(
        self,
        model_name,
        pipeline,
        strategy,
        X,
        y,
    ) -> ExperimentResult:

        accuracy_scores = []
        balanced_scores = []
        precision_scores = []
        recall_scores = []
        f1_scores = []
        roc_scores = []

        for fold, (train_idx, test_idx) in enumerate(
            self.cv.split(X, y),
            start=1,
        ):

            X_train = X.iloc[train_idx]
            X_test = X.iloc[test_idx]

            y_train = y.iloc[train_idx]
            y_test = y.iloc[test_idx]

            model = self.trainer.train(
                model_pipeline=clone(pipeline),
                strategy=strategy,
                X_train=X_train,
                y_train=y_train,
            )

            predictions = model.predict(X_test)

            probabilities = model.predict_proba(X_test)[:, 1]

            accuracy_scores.append(
                accuracy_score(y_test, predictions)
            )

            balanced_scores.append(
                balanced_accuracy_score(
                    y_test,
                    predictions,
                )
            )

            precision_scores.append(
                precision_score(
                    y_test,
                    predictions,
                    zero_division=0,
                )
            )

            recall_scores.append(
                recall_score(
                    y_test,
                    predictions,
                    zero_division=0,
                )
            )

            f1_scores.append(
                f1_score(
                    y_test,
                    predictions,
                    zero_division=0,
                )
            )

            roc_scores.append(
                roc_auc_score(
                    y_test,
                    probabilities,
                )
            )

        return ExperimentResult(

            model_name=model_name,

            strategy=strategy.value,

            mean_accuracy=np.mean(accuracy_scores),

            mean_balanced_accuracy=np.mean(
                balanced_scores
            ),

            mean_precision=np.mean(
                precision_scores
            ),

            mean_recall=np.mean(
                recall_scores
            ),

            mean_f1=np.mean(
                f1_scores
            ),

            mean_roc_auc=np.mean(
                roc_scores
            ),

            std_accuracy=np.std(
                accuracy_scores
            ),

            std_balanced_accuracy=np.std(
                balanced_scores
            ),

            std_precision=np.std(
                precision_scores
            ),

            std_recall=np.std(
                recall_scores
            ),

            std_f1=np.std(
                f1_scores
            ),

            std_roc_auc=np.std(
                roc_scores
            ),
        )