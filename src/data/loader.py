from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "ai4i2020.csv"


def load_data():
    """
    Load the AI4I dataset.

    Returns
    -------
    pandas.DataFrame
    """
    df = pd.read_csv(DATA_PATH)
    return df


if __name__ == "__main__":
    df = load_data()
    print(df.head())
