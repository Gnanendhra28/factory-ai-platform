from src.data.loader import load_data
from src.data.validator import validate_data
from src.data.cleaner import clean_data

from src.features.engineer import create_features

from src.models.splitter import split_data

from src.models.train import train_models

from src.models.evaluate import evaluate_models

from src.models.metrics import print_metrics

from src.models.save_model import save_model


class TrainingPipeline:

    def __init__(self):

        self.df = None

        self.models = None

        self.results = None

    def load(self):

        print("\nLoading Dataset...")

        self.df = load_data()

    def validate(self):

        print("\nValidating Dataset...")

        validate_data(self.df)

    def clean(self):

        print("\nCleaning Dataset...")

        self.df = clean_data(self.df)

    def feature_engineering(self):

        print("\nCreating Features...")

        self.df = create_features(self.df)

    def split(self):

        print("\nSplitting Dataset...")

        (
            self.X_train,
            self.X_test,
            self.y_train,
            self.y_test
        ) = split_data(self.df)

    def train(self):

        print("\nTraining Models...")

        self.models = train_models(

            self.X_train,

            self.y_train

        )

    def evaluate(self):

        print("\nEvaluating Models...")

        self.results = evaluate_models(

            self.models,

            self.X_test,

            self.y_test

        )

        self.metrics = print_metrics(

            self.results

        )

    def save_best_model(self):

        best = self.metrics["F1"].idxmax()

        save_model(

            self.models[best],

            "best_model.pkl"

        )

        print("\nBest Model :", best)

    def run(self):

        self.load()

        self.validate()

        self.clean()

        self.feature_engineering()

        self.split()

        self.train()

        self.evaluate()

        self.save_best_model()