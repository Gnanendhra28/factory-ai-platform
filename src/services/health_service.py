class HealthService:

    @staticmethod
    def calculate(df):

        return float(
            df["Health Score"].iloc[0]
        )