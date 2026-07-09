from sklearn.model_selection import GridSearchCV


def tune_random_forest(
    pipeline,
    X_train,
    y_train
):

    parameters = {

        "model__n_estimators": [
            100,
            200
        ],

        "model__max_depth": [
            5,
            10,
            20
        ],

        "model__min_samples_split": [
            2,
            5
        ]

    }

    search = GridSearchCV(

        estimator=pipeline,

        param_grid=parameters,

        scoring="f1",

        cv=5,

        n_jobs=-1

    )

    search.fit(
        X_train,
        y_train
    )

    print(search.best_params_)

    return search.best_estimator_