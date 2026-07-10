import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score


def evaluate_cv(pipeline, X, y):

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    scores = cross_val_score(pipeline, X, y, cv=cv, scoring="f1")

    print("\nCross Validation Scores")

    print(scores)

    print("\nAverage F1")

    print(np.mean(scores))

    return scores
