import argparse

from src.pipeline import (
    run_training_pipeline,
    run_cross_validation_pipeline,
    run_imbalance_pipeline,
)


PIPELINES = {
    "train": run_training_pipeline,
    "cv": run_cross_validation_pipeline,
    "imbalance": run_imbalance_pipeline,
}


def main():

    parser = argparse.ArgumentParser(
        description="SmartFactory AI Platform"
    )

    parser.add_argument(
        "--stage",
        required=True,
        choices=PIPELINES.keys(),
        help="Pipeline to execute",
    )

    args = parser.parse_args()

    PIPELINES[args.stage]()


if __name__ == "__main__":
    main()