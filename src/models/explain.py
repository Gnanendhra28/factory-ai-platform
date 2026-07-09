import shap
import matplotlib.pyplot as plt


def explain_model(
    pipeline,
    X_train
):

    model = pipeline.named_steps["model"]

    preprocessor = pipeline.named_steps["preprocessor"]

    X_processed = preprocessor.transform(
        X_train
    )

    explainer = shap.Explainer(
        model
    )

    shap_values = explainer(
        X_processed
    )

    shap.plots.bar(
        shap_values
    )

    plt.show()