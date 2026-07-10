import pandas as pd

import optuna
from src.evaluation.model_factory import build_model_pipelines
from src.tuning.objective import ObjectiveFactory


df = pd.read_csv("data/processed/processed_ai4i.csv")

target = "Machine failure"

X = df.drop(columns=[target])

y = df[target]

models = build_model_pipelines(X)

objective = ObjectiveFactory(
    model_name="lightgbm",
    pipeline=models["lightgbm"],
    X=X,
    y=y,
)

study = optuna.create_study(direction="maximize")

study.optimize(
    objective,
    n_trials=5,
)

print(study.best_value)

print(study.best_params)
