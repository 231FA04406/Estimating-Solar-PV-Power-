"""FastAPI inference service. Model is loaded from the frozen MLflow registry version."""
from pathlib import Path
from functools import lru_cache
import joblib
import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict

ROOT = Path(__file__).resolve().parents[1]
app = FastAPI(title="Solar PV Power Prediction API", version="1.0.0")

class SolarInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    record_id: str = "api_record"
    forecast_irradiance: float = Field(ge=0, le=1100)
    cloud_cover: float = Field(ge=0, le=100)
    module_temperature: float = Field(ge=20, le=75)
    soiling_index: float = Field(ge=0, le=25)
    inverter_efficiency: float = Field(ge=85, le=99)
    available_capacity: float = Field(ge=100, le=500)
    shading_fraction: float = Field(ge=0, le=35)
    rain_expected: int = Field(ge=0, le=1)

@lru_cache(maxsize=1)
def load_model():
    version_file = ROOT / "models" / "registry_version.txt"
    if not version_file.exists():
        raise RuntimeError("Model not trained. Run the Prefect pipeline first.")
    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    version = version_file.read_text().strip()
    try:
        return mlflow.pyfunc.load_model(f"models:/SolarPVPower/{version}")
    except Exception:
        # Local frozen copy is a recovery fallback for offline lab execution.
        return joblib.load(ROOT / "models" / "final_pipeline.joblib")

@app.get("/health")
def health():
    return {"status": "ok", "service": "solar-pv-predictor"}

@app.post("/predict")
def predict(payload: SolarInput):
    try:
        model = load_model()
        row = pd.DataFrame([payload.model_dump()]).drop(columns=["record_id"])
        prediction = float(model.predict(row)[0])
        return {
            "record_id": payload.record_id,
            "predicted_solar_output_kw": round(max(0.0, prediction), 3),
            "unit": "kW",
        }
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
