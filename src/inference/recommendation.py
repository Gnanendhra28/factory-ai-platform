def maintenance_recommendation(
    probability,
    health_score
):

    if probability > 0.90:

        return {

            "risk": "Critical",

            "action": "Immediate shutdown and maintenance"

        }

    if probability > 0.70:

        return {

            "risk": "High",

            "action": "Schedule maintenance today"

        }

    if probability > 0.40:

        return {

            "risk": "Medium",

            "action": "Inspect machine"

        }

    return {

        "risk": "Low",

        "action": "Continue operation"

    }