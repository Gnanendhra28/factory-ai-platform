"""
Trainer Module

Responsible for:
1. Loading dataset from PostgreSQL
2. Feature Engineering
3. Train/Test Split
4. Training Multiple Models
5. Evaluating Models
6. Saving Models
7. Registering Best Model
"""

from pathlib import Path

from database.load_dataset import load_dataset
from src.features.engineer import create_features
from src.models.splitter import split_data
from src.models.train import train_models
from src.models.evaluate import evaluate_models
from src.models.metrics import print_metrics
from src.models.save_model import save_model
from src.models.registry import register_model


class Trainer:

    def __init__(self):
        self.df = None

        self.X_train = None
        self.X_test = None

        self.y_train = None
        self.y_test = None

        self.models = None
        self.results = None
        self.metrics = None

    # ------------------------------
    # Load Dataset
    # ------------------------------
    def load(self):

        print("=" * 60)
        print("Loading Dataset from PostgreSQL")
        print("=" * 60)

        self.df = load_dataset()

        print(f"Dataset Shape: {self.df.shape}")

    # ------------------------------
    # Feature Engineering
    # ------------------------------
    def engineer_features(self):

        print("\nCreating Engineered Features...")

        self.df = create_features(self.df)

        print("Feature Engineering Completed")

    # ------------------------------
    # Train Test Split
    # ------------------------------
    def split(self):

        print("\nSplitting Dataset...")

        (
            self.X_train,
            self.X_test,
            self.y_train,
            self.y_test
        ) = split_data(self.df)

        print("Train Shape :", self.X_train.shape)
        print("Test Shape  :", self.X_test.shape)

    # ------------------------------
    # Train Models
    # ------------------------------
    def train(self):

        print("\nTraining Models...")

        self.models = train_models(
            self.X_train,
            self.y_train
        )

        print("Training Completed")

    # ------------------------------
    # Evaluate
    # ------------------------------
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

    # ------------------------------
    # Save Models
    # ------------------------------
    def save_models(self):

        print("\nSaving Models...")

        Path("data/models").mkdir(
            parents=True,
            exist_ok=True
        )

        for model_name, model in self.models.items():

            filename = (
                model_name
                .lower()
                .replace(" ", "_")
                + ".pkl"
            )

            save_model(
                model,
                filename
            )

        print("All Models Saved")

    # ------------------------------
    # Save Best Model
    # ------------------------------
    def save_best_model(self):

        best_model_name = self.metrics["F1"].idxmax()

        best_model = self.models[best_model_name]

        save_model(
            best_model,
            "best_model.pkl"
        )

        print(f"\nBest Model : {best_model_name}")

        register_model(
            best_model_name,
            self.results[best_model_name]
        )

    # ------------------------------
    # Complete Pipeline
    # ------------------------------
    def run(self):

        self.load()

        self.engineer_features()

        self.split()

        self.train()

        self.evaluate()

        self.save_models()

        self.save_best_model()

        print("\n" + "=" * 60)
        print("SMART FACTORY AI TRAINING COMPLETED")
        print("=" * 60)