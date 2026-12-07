"""DriveWise AI FastAPI application configured for Vercel deployment."""
from pathlib import Path
import json

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "saved-model"
MODEL_PATH = MODEL_DIR / "model.joblib"
REFERENCE_YEAR = 2025

app = FastAPI(
    title="DriveWise AI - Pakistan Used Cars Price Predictor API",
    description="Lab 07 API using the saved Lab 06 Multiple Linear Regression model.",
    version="1.1.0",
)

OPTIONS = {
    "models": ["Mehran VXR", "Alto", "Cultus VXR", "City IVTEC", "Civic", "Corolla GLI"],
    "fuels": ["Petrol", "CNG"],
    "minimum_year": 2005,
    "maximum_year": 2018,
    "maximum_km": 300000,
    "reference_year": REFERENCE_YEAR,
}

# Load once when the Vercel Python function initializes. The model file is
# included in the GitHub repository under saved-model/.
if not MODEL_PATH.is_file():
    raise RuntimeError(f"Saved model is missing: {MODEL_PATH}")
model = joblib.load(MODEL_PATH)
metadata_path = MODEL_DIR / "metadata.json"
metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}


class CarInput(BaseModel):
    model: str = Field(..., description="Car model from /api/options")
    year: int = Field(..., ge=2005, le=2018)
    km_driven: float = Field(..., gt=0, le=300000)
    fuel: str = Field(..., description="Petrol or CNG")

    @field_validator("model")
    @classmethod
    def validate_model(cls, value: str) -> str:
        value = value.strip()
        if value not in OPTIONS["models"]:
            raise ValueError(f"Choose one of: {', '.join(OPTIONS['models'])}")
        return value

    @field_validator("fuel")
    @classmethod
    def normalize_fuel(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized == "cng":
            return "CNG"
        if normalized == "petrol":
            return "Petrol"
        raise ValueError("Fuel must be Petrol or CNG.")


@app.get("/", include_in_schema=False)
def website_home():
    """Serve the website entry page; Vercel serves /public assets from its CDN."""
    return FileResponse(BASE_DIR / "public" / "index.html", media_type="text/html")


@app.get("/api")
def api_home():
    return {
        "message": "DriveWise AI API is running",
        "health": "/api/health",
        "options": "/api/options",
        "prediction": "/api/predict",
        "docs": "/docs",
    }


@app.get("/api/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.get("/api/options")
def options():
    return OPTIONS


@app.post("/api/predict")
def predict(car: CarInput):
    age = REFERENCE_YEAR - car.year
    km_k = car.km_driven / 1000.0
    cng = 1 if car.fuel == "CNG" else 0
    features = pd.DataFrame([{
        "Age": age,
        "KM_k": km_k,
        "CNG": cng,
        "Model": car.model,
    }])

    try:
        estimate_lakh = float(model.predict(features)[0])
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Prediction could not be generated.") from exc

    # Avoid presenting a negative predicted selling price.
    estimate_lakh = max(0.0, estimate_lakh)
    return {
        "estimated_price_lakh": round(estimate_lakh, 2),
        "estimated_price_pkr": round(estimate_lakh * 100000),
        "currency": "PKR",
        "unit": "lakh",
        "car": {
            "model": car.model,
            "year": car.year,
            "km_driven": car.km_driven,
            "fuel": car.fuel,
            "age_used_for_model": age,
        },
        "warning": "This is an approximate estimate based on the training dataset, not a guaranteed market price.",
    }


# Vercel serves files in /public directly from its CDN. The mount keeps the
# same assets available when running locally with uvicorn/TestClient.
app.mount("/", StaticFiles(directory=str(BASE_DIR / "public"), html=True), name="frontend")
