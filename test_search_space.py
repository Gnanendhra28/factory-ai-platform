import optuna

from src.tuning import SearchSpaceFactory


def objective(trial):

    params = SearchSpaceFactory.get_search_space(
        "lightgbm",
        trial,
    )

    print(params)

    return 0.0


study = optuna.create_study()

study.optimize(
    objective,
    n_trials=3,
)
