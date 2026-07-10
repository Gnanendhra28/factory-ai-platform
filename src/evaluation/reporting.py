# src/evaluation/reporting.py
from __future__ import annotations

import html
from pathlib import Path
from typing import Optional

import matplotlib


matplotlib.use("Agg")  # Headless/server-safe backend

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    auc,
    precision_recall_curve,
    roc_curve,
)
from sklearn.pipeline import Pipeline  # noqa: E402


def save_confusion_matrix_plot(
    y_true,
    y_pred,
    output_path: Path,
    title: str = "Confusion Matrix",
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        ax=ax,
        cmap="Blues",
        colorbar=False,
        values_format="d",
    )
    ax.set_title(title)
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_roc_curve_plot(
    y_true,
    y_score,
    output_path: Path,
    title: str = "ROC Curve",
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
    ax.plot([0, 1], [0, 1], linestyle="--", label="Random baseline")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_precision_recall_curve_plot(
    y_true,
    y_score,
    output_path: Path,
    title: str = "Precision-Recall Curve",
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    precision, recall, _ = precision_recall_curve(y_true, y_score)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(recall, precision)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _extract_feature_names_from_pipeline(model: Pipeline) -> list[str]:
    preprocessor = model.named_steps.get("preprocessor")
    if preprocessor is None:
        return []

    try:
        names = preprocessor.get_feature_names_out()
        return [str(n) for n in names]
    except (AttributeError, NotImplementedError):
        return []


def save_feature_importance_plot(
    fitted_model: Pipeline,
    output_path: Path,
    top_n: int = 20,
    title: str = "Feature Importance",
) -> bool:
    """
    Save a feature importance chart if the estimator supports it.

    Supports:
    - feature_importances_
    - coef_ (absolute value)
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not hasattr(fitted_model, "named_steps"):
        return False

    estimator = fitted_model.named_steps.get("model")
    if estimator is None:
        return False

    feature_names = _extract_feature_names_from_pipeline(fitted_model)
    importances = None

    if hasattr(estimator, "feature_importances_"):
        importances = np.asarray(estimator.feature_importances_, dtype=float)

    elif hasattr(estimator, "coef_"):
        coef = np.asarray(estimator.coef_, dtype=float)
        importances = np.mean(np.abs(coef), axis=0)

    if importances is None or len(importances) == 0:
        return False

    if feature_names and len(feature_names) == len(importances):
        importance_df = pd.DataFrame(
            {"feature": feature_names, "importance": importances}
        ).sort_values("importance", ascending=False)
    else:
        importance_df = pd.DataFrame(
            {
                "feature": [f"feature_{i}" for i in range(len(importances))],
                "importance": importances,
            }
        ).sort_values("importance", ascending=False)

    importance_df = importance_df.head(top_n).sort_values("importance", ascending=True)

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(importance_df["feature"], importance_df["importance"])
    ax.set_title(title)
    ax.set_xlabel("Importance")
    ax.grid(True, axis="x", alpha=0.25)

    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return True


def generate_training_report(
    summary_df: pd.DataFrame,
    fold_df: pd.DataFrame,
    best_model_name: str,
    reports_dir: Path,
    feature_importance_path: Optional[Path] = None,
) -> Path:
    """
    Generate a clean HTML report with:
    - model comparison summary
    - fold-level metrics
    - best model highlight
    - artifact links
    """
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / "training_report.html"

    summary_table = summary_df.sort_values(
        by=[
            "mean_f1",
            "mean_roc_auc",
            "mean_recall",
            "mean_precision",
            "mean_accuracy",
        ],
        ascending=False,
    ).to_html(index=False, classes="table", border=0)
    fold_table = fold_df.to_html(
        index=False,
        classes="table",
        border=0,
    )

    feature_importance_html = ""

    if (
        feature_importance_path
        and feature_importance_path.exists()
    ):
        artifact = html.escape(
            str(
                feature_importance_path.relative_to(
                    reports_dir.parent
                )
            )
        )

        image = html.escape(
            feature_importance_path.name
        )

        feature_importance_html = f"""
    <section>
        <h2>Feature Importance</h2>
        <p>
            Generated artifact:
            <code>{artifact}</code>
        </p>
        <img
            src="{image}"
            alt="Feature Importance"
            style="max-width:100%;height:auto;"
        >
    </section>
    """

    html_content = f"""
    <!doctype html>
    <html lang="en">
    <head>
        <meta charset="utf-8">
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <title>SmartFactory AI - Training Report</title>
        <style>
            body {{
                font-family: Arial, sans-serif;
                margin: 0;
                padding: 32px;
                background: #f7f7f7;
                color: #111;
            }}
            .container {{
                max-width: 1200px;
                margin: 0 auto;
                background: #fff;
                padding: 28px;
                border-radius: 16px;
                box-shadow: 0 8px 30px rgba(0,0,0,0.08);
            }}
            h1, h2, h3 {{
                margin-top: 0;
            }}
            .badge {{
                display: inline-block;
                padding: 8px 14px;
                border-radius: 999px;
                background: #111827;
                color: white;
                font-weight: 600;
                margin-bottom: 16px;
            }}
            .table {{
                width: 100%;
                border-collapse: collapse;
                margin-bottom: 24px;
            }}
            .table th, .table td {{
                border: 1px solid #e5e7eb;
                padding: 10px;
                text-align: left;
            }}
            .table th {{
                background: #f3f4f6;
            }}
            code {{
                background: #f3f4f6;
                padding: 2px 6px;
                border-radius: 6px;
            }}
            section {{
                margin-bottom: 32px;
            }}
            img {{
                border: 1px solid #e5e7eb;
                border-radius: 12px;
                padding: 8px;
                background: white;
            }}
        </style>
    </head>
    <body>
        <div class="container">
            <div class="badge">SmartFactory AI • Sprint 5.2 • Cross-Validation</div>
            <h1>Training Report</h1>
            <section>
                <h2>Best Model</h2>
                <p><strong>{html.escape(best_model_name)}</strong></p>
            </section>

            <section>
                <h2>Model Comparison Summary</h2>
                {summary_table}
            </section>

            <section>
                <h2>Fold-Level Results</h2>
                {fold_table}
            </section>

            {feature_importance_html}
        </div>
    </body>
    </html>
    """

    report_path.write_text(html_content, encoding="utf-8")
    return report_path
