import pandas as pd

from src.features.engineer import create_features
from src.inference.recommendation import maintenance_recommendation
from src.models.load_model import load_model


class Predictor:

    def __init__(self):

        self.model = load_model("data/models/best_model.pkl")

    def predict(self, machine):

        df = pd.DataFrame(
            [
                {
                    "Type": machine.Type,
                    "Air temperature [K]": machine.Air_temperature_K,
                    "Process temperature [K]": machine.Process_temperature_K,
                    "Rotational speed [rpm]": machine.Rotational_speed_rpm,
                    "Torque [Nm]": machine.Torque_Nm,
                    "Tool wear [min]": machine.Tool_wear_min,
                }
            ]
        )

        df = create_features(df)

        prediction = self.model.predict(df)[0]

        probability = self.model.predict_proba(df)[0][1]

        health = df["Health Score"].iloc[0]

        recommendation = maintenance_recommendation(probability, health)

        return {
            "prediction": int(prediction),
            "failure_probability": float(probability),
            "health_score": float(health),
            "recommendation": recommendation,
        }
