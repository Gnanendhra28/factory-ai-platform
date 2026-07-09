from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import roc_auc_score


def evaluate_models(
    trained_models,
    X_test,
    y_test
):

    results = {}

    for name, model in trained_models.items():

        predictions = model.predict(
            X_test
        )

        probabilities = model.predict_proba(
            X_test
        )[:, 1]

        results[name] = {

            "Accuracy": accuracy_score(
                y_test,
                predictions
            ),

            "Precision": precision_score(
                y_test,
                predictions
            ),

            "Recall": recall_score(
                y_test,
                predictions
            ),

            "F1": f1_score(
                y_test,
                predictions
            ),

            "ROC-AUC": roc_auc_score(
                y_test,
                probabilities
            )
        }

    return results