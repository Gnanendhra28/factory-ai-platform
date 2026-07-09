from sklearn.model_selection import train_test_split

from src.models.config import (
    TARGET,
    DROP_COLUMNS,
    TEST_SIZE,
    RANDOM_STATE,
)


def split_data(df):

    X = df.drop(columns=DROP_COLUMNS)
    y = df[TARGET]

    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )