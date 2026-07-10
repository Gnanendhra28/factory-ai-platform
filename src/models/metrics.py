import pandas as pd


def print_metrics(results):

    df = pd.DataFrame(results).T

    print(df)

    return df
