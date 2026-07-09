from pathlib import Path
import pandas as pd


def save_processed_data(df: pd.DataFrame):

    output_path = Path("data/processed/processed_ai4i.csv")

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        output_path,
        index=False
    )

    print(f"\nProcessed dataset saved to:\n{output_path}")