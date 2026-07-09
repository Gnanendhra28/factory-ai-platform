from src.models.load_model import load_model


class ModelService:

    def __init__(self):

        self.model = load_model(
            "data/models/best_model.pkl"
        )

    def predict(self, df):

        prediction = self.model.predict(df)[0]

        probability = self.model.predict_proba(df)[0][1]

        return prediction, probability