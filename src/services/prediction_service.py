import pandas as pd

from src.services.feature_service import FeatureService
from src.services.health_service import HealthService
from src.services.model_service import ModelService
from src.services.recommendation_service import RecommendationService


class PredictionService:

    def __init__(self):

        self.model_service = ModelService()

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

        df = FeatureService.transform(df)

        prediction, probability = self.model_service.predict(df)

        health = HealthService.calculate(df)

        recommendation = RecommendationService.recommend(probability)

        return {
            "prediction": int(prediction),
            "failure_probability": round(float(probability), 4),
            "health_score": round(float(health), 2),
            "recommendation": recommendation,
        }
