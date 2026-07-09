import pandas as pd


def create_features(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    df["Temperature Difference"] = (
        df["Process temperature [K]"]
        - df["Air temperature [K]"]
    )

    df["Power Estimate"] = (
        df["Torque [Nm]"]
        * df["Rotational speed [rpm]"]
    )

    df["Wear Rate"] = (
        df["Tool wear [min]"]
        /
        (df["Rotational speed [rpm]"] + 1)
    )

    df["Temperature Stress"] = (
        df["Process temperature [K]"]
        * df["Torque [Nm]"]
    )

    health = (
        100
        - (df["Tool wear [min]"] * 0.2)
        - (df["Temperature Difference"] * 1.5)
    )

    df["Health Score"] = health.clip(0, 100)

    return df