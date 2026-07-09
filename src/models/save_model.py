from pathlib import Path
import joblib


def save_model(model, filename):

    output_dir = Path("data/models")

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    filepath = output_dir / filename

    joblib.dump(
        model,
        filepath
    )

    print(f"Model saved to {filepath}")