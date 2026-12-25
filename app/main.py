from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field


ROOT = Path(__file__).resolve().parents[1]
app = FastAPI(title="Predictive Maintenance API")
model = joblib.load(ROOT / "models" / "model.joblib")


class MachineData(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    type: str = Field(alias="Type")
    air_temperature: float = Field(alias="Air temperature [K]")
    process_temperature: float = Field(alias="Process temperature [K]")
    rotational_speed: float = Field(alias="Rotational speed [rpm]")
    torque: float = Field(alias="Torque [Nm]")
    tool_wear: float = Field(alias="Tool wear [min]")


@app.get("/")
def root():
    return {"status": "ok"}


@app.post("/predict")
def predict(machine: MachineData):
    frame = pd.DataFrame([{
        "Type": machine.type,
        "Air temperature [K]": machine.air_temperature,
        "Process temperature [K]": machine.process_temperature,
        "Rotational speed [rpm]": machine.rotational_speed,
        "Torque [Nm]": machine.torque,
        "Tool wear [min]": machine.tool_wear,
    }])
    probability = float(model.predict_proba(frame)[0][1])
    return {
        "machine_failure": probability >= 0.5,
        "failure_probability": round(probability, 4),
    }
