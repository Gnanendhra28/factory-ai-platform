import json
from pathlib import Path


def register_model(

    model_name,

    metrics

):

    registry = {

        "model": model_name,

        "metrics": metrics

    }

    Path("artifacts").mkdir(
        exist_ok=True
    )

    with open(
        "artifacts/model_registry.json",
        "w"
    ) as file:

        json.dump(
            registry,
            file,
            indent=4
        )

    print("\nModel Registered")