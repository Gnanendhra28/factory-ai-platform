"""
Class imbalance handling utilities.
"""

from imblearn.over_sampling import SMOTE


def apply_smote(X_train, y_train):
    """
    Balance the training dataset using SMOTE.

    Parameters
    ----------
    X_train : pd.DataFrame
    y_train : pd.Series

    Returns
    -------
    X_resampled
    y_resampled
    """

    smote = SMOTE(
        random_state=42
    )

    X_resampled, y_resampled = smote.fit_resample(
        X_train,
        y_train
    )

    print("\nSMOTE Applied Successfully")

    print("Before:")
    print(y_train.value_counts())

    print("\nAfter:")
    print(y_resampled.value_counts())

    return X_resampled, y_resampled