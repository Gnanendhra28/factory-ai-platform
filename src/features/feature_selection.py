import pandas as pd


def get_features_and_target(df: pd.DataFrame):
    """
    Separate features and target.

    Returns
    -------
    X
    y
    """

    target = "Machine failure"

    drop_columns = [
        "UDI",
        "Product ID",
        "Machine failure",
        "TWF",
        "HDF",
        "PWF",
        "OSF",
        "RNF",
    ]

    X = df.drop(columns=drop_columns)

    y = df[target]

    return X, y
