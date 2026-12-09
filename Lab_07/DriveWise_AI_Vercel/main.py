"""DriveWise AI — FastAPI application for Vercel and local development."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator

from feature_engineering import MODEL_CATEGORIES

ROOT = Path(__file__).resolve().parent
PUBLIC_DIR = ROOT / "public"
MODEL_DIR = ROOT / "saved-model"
MODEL_PATH = MODEL_DIR / "model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"
METADATA_PATH = MODEL_DIR / "metadata.json"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("drivewise")

SUPPORTED_MODELS = {
    "Mehran VXR": {"brand": "Suzuki", "training_rows": 446, "fuel_types": ["Petrol", "CNG"]},
    "Alto": {"brand": "Suzuki", "training_rows": 1027, "fuel_types": ["Petrol", "CNG"]},
    "Cultus VXR": {"brand": "Suzuki", "training_rows": 1151, "fuel_types": ["Petrol", "CNG"]},
    "City IVTEC": {"brand": "Honda", "training_rows": 295, "fuel_types": ["Petrol", "CNG"]},
    "Corolla GLI": {"brand": "Toyota", "training_rows": 745, "fuel_types": ["Petrol", "CNG"]},
}
UNAVAILABLE_MODELS = [{
    "model": "Civic",
    "reason": "No exact Civic records remained after the Lab 06 filters. The app does not claim a reliable estimate for it."
}]
YEAR_MIN, YEAR_MAX = 2005, 2018
KM_MIN, KM_MAX = 100, 1_000_000
FUEL_TYPES = ["Petrol", "CNG"]

app = FastAPI(
    title="DriveWise AI API",
    description="Used-car price estimation using the saved Lab 06 Multiple Linear Regression model.",
    version="1.0.0",
)

MODEL = None
MODEL_LOAD_ERROR = None
try:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Saved model file not found: {MODEL_PATH}")
    MODEL = joblib.load(MODEL_PATH)
    logger.info("DriveWise model loaded successfully from %s", MODEL_PATH)
except Exception as exc:  # Keep the UI available and expose a clear health status.
    MODEL_LOAD_ERROR = f"{type(exc).__name__}: {exc}"
    logger.exception("Could not load DriveWise model")


class PredictionRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    model: str = Field(..., description="Supported car model from /options")
    year: int = Field(..., ge=YEAR_MIN, le=YEAR_MAX)
    km: int = Field(..., ge=KM_MIN, le=KM_MAX, description="Odometer reading in kilometres")
    fuel: Literal["Petrol", "CNG"]
    brand: str | None = Field(default=None, description="Optional brand; checked against the selected model")

    @field_validator("model")
    @classmethod
    def supported_model(cls, value: str) -> str:
        if value not in SUPPORTED_MODELS:
            allowed = ", ".join(SUPPORTED_MODELS)
            raise ValueError(f"Model '{value}' is not supported by this dataset. Choose: {allowed}.")
        return value

    @field_validator("brand")
    @classmethod
    def clean_brand(cls, value: str | None) -> str | None:
        return value.strip() if value else value


@app.get("/", include_in_schema=False)
async def home():
    index_file = PUBLIC_DIR / "index.html"
    if not index_file.is_file():
        raise HTTPException(status_code=500, detail="Website file is missing from the deployment package.")
    return FileResponse(index_file, media_type="text/html")


@app.get("/health")
@app.get("/api/health", include_in_schema=False)
async def health():
    ready = MODEL is not None
    return {
        "status": "ok" if ready else "degraded",
        "service": "DriveWise AI",
        "model_loaded": ready,
        "model_name": "Lab 06 Multiple Linear Regression",
        "error": MODEL_LOAD_ERROR,
    }


@app.get("/options")
@app.get("/api/options", include_in_schema=False)
async def options():
    return {
        "models": [
            {"model": name, **details}
            for name, details in SUPPORTED_MODELS.items()
        ],
        "unavailable_models": UNAVAILABLE_MODELS,
        "years": list(range(YEAR_MIN, YEAR_MAX + 1)),
        "fuel_types": FUEL_TYPES,
        "km_min": KM_MIN,
        "km_max": KM_MAX,
        "currency": "PKR",
        "price_unit": "lakh",
        "model_ready": MODEL is not None,
    }


@app.post("/predict")
@app.post("/api/predict", include_in_schema=False)
async def predict(payload: PredictionRequest):
    if MODEL is None:
        raise HTTPException(
            status_code=503,
            detail="The saved prediction model is not available. Check the Vercel build logs and saved-model/model.joblib.",
        )

    expected_brand = SUPPORTED_MODELS[payload.model]["brand"]
    if payload.brand and payload.brand.casefold() != expected_brand.casefold():
        raise HTTPException(status_code=422, detail=f"{payload.model} belongs to {expected_brand}. Please check the brand.")
    if payload.fuel not in SUPPORTED_MODELS[payload.model]["fuel_types"]:
        raise HTTPException(status_code=422, detail=f"{payload.fuel} is not listed for {payload.model} in the training data.")

    row = pd.DataFrame([{
        "Model": payload.model,
        "Year": payload.year,
        "KMs Driven": payload.km,
        "Fuel": payload.fuel,
    }])
    try:
        value = float(MODEL.predict(row)[0])
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Prediction failed while processing the saved model. Check the server logs.") from exc

    if not (value > 0 and value < 1000):
        raise HTTPException(status_code=422, detail="The model produced an implausible estimate for these inputs. Try another supported car entry.")

    warning = "Estimate only. It is based on historical dataset records and is not a guaranteed market price."
    if payload.km > 300_000:
        warning += " This mileage is above 300,000 km; treat the estimate with extra caution."
    return {
        "model": payload.model,
        "brand": expected_brand,
        "year": payload.year,
        "km": payload.km,
        "fuel": payload.fuel,
        "estimate_lakh": round(value, 2),
        "estimate_pkr": int(round(value * 100_000)),
        "currency": "PKR",
        "unit": "lakh",
        "typical_test_mae_lakh": 1.06,
        "warning": warning,
    }


@app.get("/model-info")
async def model_info():
    if not METADATA_PATH.is_file() or not METRICS_PATH.is_file():
        raise HTTPException(status_code=503, detail="Model documentation files are missing.")
    return {
        "metadata": json.loads(METADATA_PATH.read_text(encoding="utf-8")),
        "metrics": json.loads(METRICS_PATH.read_text(encoding="utf-8")),
    }


# Public CSS/JS are served from the same origin, so browser CORS setup is not needed.
app.mount("/static", StaticFiles(directory=str(PUBLIC_DIR), check_dir=True), name="static")
