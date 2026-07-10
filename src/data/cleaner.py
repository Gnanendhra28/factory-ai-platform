import pandas as pd


def clean_data(df: pd.DataFrame):

    df = df.copy()

    # Remove duplicate rows
    df = df.drop_duplicates()

    # Remove leading/trailing spaces
    df.columns = df.columns.str.strip()

    return df
