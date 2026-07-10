import pandas as pd


def validate_data(df: pd.DataFrame):
    print("=" * 50)
    print("DATA VALIDATION REPORT")
    print("=" * 50)

    print("\nShape")
    print(df.shape)

    print("\nMissing Values")
    print(df.isnull().sum())

    print("\nDuplicate Rows")
    print(df.duplicated().sum())

    print("\nData Types")
    print(df.dtypes)
