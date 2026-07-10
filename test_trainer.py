import pandas as pd

from src.evaluation.model_factory import build_model_pipelines
from src.imbalance import (
    ImbalanceTrainer,
    SamplingStrategy,
)


df = pd.read_csv("data/processed/processed_ai4i.csv")

target = "Machine failure"

X = df.drop(columns=[target])
y = df[target]

models = build_model_pipelines(X)

trainer = ImbalanceTrainer()

for strategy in SamplingStrategy:

    print("=" * 60)
    print(strategy)

    model = trainer.train(
        models["lightgbm"],
        strategy,
        X,
        y,
    )

    print(type(model))
