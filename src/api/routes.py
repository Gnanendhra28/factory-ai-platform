from fastapi import APIRouter

from src.services.prediction_service import PredictionService
from src.inference.schemas import MachineInput

router = APIRouter()

service = PredictionService()


@router.post("/predict")
def predict(machine: MachineInput):

    return service.predict(machine)