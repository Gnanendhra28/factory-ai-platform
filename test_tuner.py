import pandas as pd

from src.evaluation.model_factory import build_model_pipelines

from src.tuning import OptunaTuner

df = pd.read_csv(
    "data/processed/processed_ai4i.csv"
)

target = "Machine failure"

X = df.drop(columns=[target])

y = df[target]

models = build_model_pipelines(X)

tuner = OptunaTuner(

    model_name="lightgbm",

    pipeline=models["lightgbm"],

    X=X,

    y=y,

)

study = tuner.optimize(
    n_trials=5,
)

print(study.best_value)

print(study.best_params)

tuner.train_best_model(
    study,
)