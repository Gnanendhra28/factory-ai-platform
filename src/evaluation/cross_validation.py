"""
SmartFactory AI
Enterprise Cross Validation Engine

This module provides the complete evaluation engine used across
the entire SmartFactory AI platform.

Responsibilities
----------------
1. Cross Validation
2. Metric Computation
3. Model Comparison
4. Summary Generation
5. Backward Compatible API

Used By
-------
- train_pipeline.py
- cross_validation_pipeline.py
- imbalance/
- tuning/
- reporting.py
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

logger = logging.getLogger(__name__)


# ============================================================
# Fold Metrics
# ============================================================


@dataclass(slots=True)
class FoldMetrics:
    """
    Metrics computed for one fold.
    """

    fold: int

    accuracy: float

    balanced_accuracy: float

    precision: float

    recall: float

    f1: float

    roc_auc: float


# ============================================================
# Complete Model Result
# ============================================================


@dataclass(slots=True)
class ModelEvaluationResult:
    """
    Stores everything related to one evaluated model.
    """

    model_name: str

    fold_results: List[FoldMetrics] = field(default_factory=list)

    oof_true: List[int] = field(default_factory=list)

    oof_pred: List[int] = field(default_factory=list)

    oof_score: List[float] = field(default_factory=list)

    # --------------------------------------------------------

    def add_fold_result(
        self,
        metrics: FoldMetrics,
    ) -> None:

        self.fold_results.append(metrics)

    # --------------------------------------------------------

    @property
    def mean_accuracy(self) -> float:

        return float(
            np.mean(
                [x.accuracy for x in self.fold_results]
            )
        )

    @property
    def mean_balanced_accuracy(self) -> float:

        return float(
            np.mean(
                [x.balanced_accuracy for x in self.fold_results]
            )
        )

    @property
    def mean_precision(self) -> float:

        return float(
            np.mean(
                [x.precision for x in self.fold_results]
            )
        )

    @property
    def mean_recall(self) -> float:

        return float(
            np.mean(
                [x.recall for x in self.fold_results]
            )
        )

    @property
    def mean_f1(self) -> float:

        return float(
            np.mean(
                [x.f1 for x in self.fold_results]
            )
        )

    @property
    def mean_roc_auc(self) -> float:

        return float(
            np.mean(
                [x.roc_auc for x in self.fold_results]
            )
        )

    @property
    def std_accuracy(self) -> float:

        return float(
            np.std(
                [x.accuracy for x in self.fold_results]
            )
        )

    @property
    def std_precision(self) -> float:

        return float(
            np.std(
                [x.precision for x in self.fold_results]
            )
        )

    @property
    def std_recall(self) -> float:

        return float(
            np.std(
                [x.recall for x in self.fold_results]
            )
        )

    @property
    def std_f1(self) -> float:

        return float(
            np.std(
                [x.f1 for x in self.fold_results]
            )
        )

    @property
    def std_roc_auc(self) -> float:

        return float(
            np.std(
                [x.roc_auc for x in self.fold_results]
            )
        )


# ============================================================
# Cross Validation Engine
# ============================================================


class CrossValidationEngine:
    """
    Enterprise evaluation engine.

    All evaluation inside SmartFactory AI
    should pass through this class.
    """

    def __init__(
        self,
        n_splits: int = 5,
        shuffle: bool = True,
        random_state: int = 42,
    ):

        self.n_splits = n_splits

        self.random_state = random_state

        self.cv = StratifiedKFold(
            n_splits=n_splits,
            shuffle=shuffle,
            random_state=random_state,
        )

        logger.info(
            "CrossValidationEngine initialized "
            "(folds=%s)",
            n_splits,
        )

    # ========================================================
    # Metric Helper
    # ========================================================

    @staticmethod
    def compute_metrics(
        y_true,
        y_pred,
        y_score,
        fold: int,
    ) -> FoldMetrics:

        return FoldMetrics(

            fold=fold,

            accuracy=accuracy_score(
                y_true,
                y_pred,
            ),

            balanced_accuracy=balanced_accuracy_score(
                y_true,
                y_pred,
            ),

            precision=precision_score(
                y_true,
                y_pred,
                zero_division=0,
            ),

            recall=recall_score(
                y_true,
                y_pred,
                zero_division=0,
            ),

            f1=f1_score(
                y_true,
                y_pred,
                zero_division=0,
            ),

            roc_auc=roc_auc_score(
                y_true,
                y_score,
            ),
        )
        # ---------------------------------------------------

    def evaluate_single_model(
        self,
        model,
        model_name: str,
        X: pd.DataFrame,
        y: pd.Series,
    ) -> ModelEvaluationResult:
        """
        Perform stratified K-Fold cross validation
        for a single model.

        Parameters
        ----------
        model:
            Initialized sklearn-compatible estimator.

        model_name:
            Name of the model.

        X:
            Feature matrix.

        y:
            Target labels.

        Returns
        -------
        ModelEvaluationResult
        """

        logger.info(
            "Starting cross-validation for model: %s",
            model_name,
        )

        result = ModelEvaluationResult(
            model_name=model_name,
        )

        for fold_number, (
            train_index,
            valid_index,
        ) in enumerate(
            self.cv.split(X, y),
            start=1,
        ):

            logger.info(
                "Model=%s | Fold %d/%d",
                model_name,
                fold_number,
                self.n_splits,
            )

            X_train = X.iloc[train_index]

            X_valid = X.iloc[valid_index]

            y_train = y.iloc[train_index]

            y_valid = y.iloc[valid_index]

            estimator = clone(model)

            estimator.fit(
                X_train,
                y_train,
            )

            y_pred = estimator.predict(
                X_valid
            )

            if hasattr(
                estimator,
                "predict_proba",
            ):

                y_score = estimator.predict_proba(
                    X_valid
                )[:, 1]

            elif hasattr(
                estimator,
                "decision_function",
            ):

                y_score = estimator.decision_function(
                    X_valid
                )

            else:

                logger.warning(
                    "%s does not support probability "
                    "estimation. Using predictions.",
                    model_name,
                )

                y_score = y_pred

            metrics = self.compute_metrics(
                y_true=y_valid,
                y_pred=y_pred,
                y_score=y_score,
                fold=fold_number,
            )

            result.add_fold_result(
                metrics,
            )

            result.oof_true.extend(
                y_valid.tolist()
            )

            result.oof_pred.extend(
                y_pred.tolist()
            )

            result.oof_score.extend(
                np.asarray(
                    y_score,
                ).tolist()
            )

            logger.info(
                "Fold %d completed | "
                "Accuracy=%.4f | "
                "F1=%.4f | "
                "ROC-AUC=%.4f",
                fold_number,
                metrics.accuracy,
                metrics.f1,
                metrics.roc_auc,
            )

        logger.info(
            "Completed cross-validation for %s",
            model_name,
        )

        return result
        # ---------------------------------------------------

    def evaluate_models(
        self,
        models: Dict[str, object],
        X: pd.DataFrame,
        y: pd.Series,
    ) -> Dict[str, ModelEvaluationResult]:
        """
        Evaluate multiple models using stratified
        K-Fold cross validation.

        Parameters
        ----------
        models:
            Dictionary of model name to estimator.

        X:
            Feature matrix.

        y:
            Target labels.

        Returns
        -------
        Dict[str, ModelEvaluationResult]
            Mapping of model names to their
            corresponding evaluation results.
        """

        logger.info(
            "Starting cross-validation for %d models.",
            len(models),
        )

        evaluation_results: Dict[
            str,
            ModelEvaluationResult,
        ] = {}

        for model_name, model in models.items():

            logger.info(
                "=" * 70,
            )

            logger.info(
                "Evaluating model: %s",
                model_name,
            )

            try:

                result = self.evaluate_single_model(
                    model=model,
                    model_name=model_name,
                    X=X,
                    y=y,
                )

                evaluation_results[
                    model_name
                ] = result

                logger.info(
                    "%s completed successfully.",
                    model_name,
                )

                logger.info(
                    "Mean Accuracy           : %.4f",
                    result.mean_accuracy,
                )

                logger.info(
                    "Mean Balanced Accuracy  : %.4f",
                    result.mean_balanced_accuracy,
                )

                logger.info(
                    "Mean Precision          : %.4f",
                    result.mean_precision,
                )

                logger.info(
                    "Mean Recall             : %.4f",
                    result.mean_recall,
                )

                logger.info(
                    "Mean F1 Score           : %.4f",
                    result.mean_f1,
                )

                logger.info(
                    "Mean ROC-AUC            : %.4f",
                    result.mean_roc_auc,
                )

            except Exception:

                logger.exception(
                    "Cross-validation failed "
                    "for model '%s'.",
                    model_name,
                )

        logger.info(
            "=" * 70,
        )

        logger.info(
            "Cross-validation finished."
        )

        logger.info(
            "Successfully evaluated %d/%d models.",
            len(evaluation_results),
            len(models),
        )

        return evaluation_results
        # ---------------------------------------------------

    @staticmethod
    def create_summary_dataframe(
        evaluation_results: Dict[
            str,
            ModelEvaluationResult,
        ],
    ) -> pd.DataFrame:
        """
        Create a summary DataFrame containing the
        cross-validation metrics for all evaluated models.

        Parameters
        ----------
        evaluation_results:
            Dictionary returned by evaluate_models().

        Returns
        -------
        pd.DataFrame
            Summary table sorted by Mean ROC-AUC.
        """

        logger.info(
            "Creating cross-validation summary dataframe."
        )

        summary_rows = []

        for model_name, result in evaluation_results.items():

            summary_rows.append(
                {
                    "model": model_name,
                    "mean_accuracy": result.mean_accuracy,
                    "std_accuracy": result.std_accuracy,
                    "mean_balanced_accuracy": result.mean_balanced_accuracy,
                    "mean_precision": result.mean_precision,
                    "std_precision": result.std_precision,
                    "mean_recall": result.mean_recall,
                    "std_recall": result.std_recall,
                    "mean_f1": result.mean_f1,
                    "std_f1": result.std_f1,
                    "mean_roc_auc": result.mean_roc_auc,
                    "std_roc_auc": result.std_roc_auc,
                }
            )

        summary_df = pd.DataFrame(summary_rows)

        if summary_df.empty:

            logger.warning(
                "No evaluation results available. "
                "Returning an empty summary dataframe."
            )

            return summary_df
        summary_df = summary_df.sort_values(
            by=[
                "mean_f1",
                "mean_roc_auc",
                "mean_recall",
                "mean_precision",
                "mean_accuracy",
            ],
            ascending=False,
        ).reset_index(drop=True)

        logger.info(
            "Cross-validation summary dataframe created "
            "with %d evaluated models.",
            len(summary_df),
        )

        return summary_df
    def create_fold_dataframe(
        self,
        evaluation_results: Dict[str, ModelEvaluationResult],
    ) -> pd.DataFrame:
        """
        Create a fold-wise metrics dataframe.
        """

        logger.info("Creating fold-wise metrics dataframe.")

        rows = []

        for model_name, result in evaluation_results.items():
            for metrics in result.fold_results:
                rows.append(
                    {
                        "Model": model_name,
                        "Fold": metrics.fold,
                        "Accuracy": metrics.accuracy,
                        "Balanced Accuracy": metrics.balanced_accuracy,
                        "Precision": metrics.precision,
                        "Recall": metrics.recall,
                        "F1 Score": metrics.f1,
                        "ROC AUC": metrics.roc_auc,
                    }
                )

        fold_df = pd.DataFrame(rows)

        logger.info(
            "Fold dataframe created with %d rows.",
            len(fold_df),
        )

        return fold_df
def evaluate_models_with_cv(
    models: Dict[str, object],
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
    shuffle: bool = True,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, ModelEvaluationResult]]:
    logger.info("Starting enterprise cross-validation pipeline.")

    engine = CrossValidationEngine(
        n_splits=n_splits,
        shuffle=shuffle,
        random_state=random_state,
    )

    evaluation_results = engine.evaluate_models(
        models=models,
        X=X,
        y=y,
    )

    summary_df = engine.create_summary_dataframe(evaluation_results)
    fold_df = engine.create_fold_dataframe(evaluation_results)

    logger.info("Enterprise cross-validation pipeline completed.")

    return (
        summary_df,
        fold_df,
        evaluation_results,
    )


# -------------------------------------------------------


def select_best_model(
    evaluation_results: Dict[
        str,
        ModelEvaluationResult,
    ],
    metric: str = "roc_auc",
) -> Tuple[str, ModelEvaluationResult]:
    """
    Select the best-performing model based on
    the specified evaluation metric.

    Supported metrics
    -----------------
    accuracy
    balanced_accuracy
    precision
    recall
    f1
    roc_auc
    """

    metric_mapping = {
        "accuracy": "mean_accuracy",
        "balanced_accuracy": "mean_balanced_accuracy",
        "precision": "mean_precision",
        "recall": "mean_recall",
        "f1": "mean_f1",
        "roc_auc": "mean_roc_auc",
    }

    if metric not in metric_mapping:
        raise ValueError(
            f"Unsupported metric '{metric}'. "
            f"Choose from: "
            f"{list(metric_mapping.keys())}"
        )

    if not evaluation_results:
        raise ValueError(
            "No evaluation results were provided."
        )

    attribute = metric_mapping[metric]

    best_name = max(
        evaluation_results,
        key=lambda name: getattr(
            evaluation_results[name],
            attribute,
        ),
    )

    best_result = evaluation_results[
        best_name
    ]

    logger.info(
        "Best model selected: %s "
        "(%s = %.4f)",
        best_name,
        metric,
        getattr(
            best_result,
            attribute,
        ),
    )

    return (
        best_name,
        best_result,
    )


# -------------------------------------------------------
# End of File
# -------------------------------------------------------