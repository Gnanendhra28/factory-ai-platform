class RecommendationService:

    @staticmethod
    def recommend(probability):

        if probability >= 0.90:

            return {
                "risk": "Critical",
                "action": "Immediate shutdown"
            }

        elif probability >= 0.70:

            return {
                "risk": "High",
                "action": "Maintenance within 24 hours"
            }

        elif probability >= 0.40:

            return {
                "risk": "Medium",
                "action": "Inspect machine"
            }

        return {
            "risk": "Low",
            "action": "Continue operation"
        }