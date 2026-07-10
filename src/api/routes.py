from fastapi import APIRouter

from src.inference.schemas import MachineInput
from src.services.prediction_service import PredictionService


router = APIRouter()

service = PredictionService()


@router.post("/predict")
def predict(machine: MachineInput):

    return service.predict(machine)
