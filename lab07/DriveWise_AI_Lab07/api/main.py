from pathlib import Path
import json
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "saved-model"
MODEL_PATH = MODEL_DIR / "model.joblib"
REFERENCE_YEAR = 2025

app = FastAPI(
    title="DriveWise AI - Pakistan Used Cars Price Predictor API",
    description="Lab 07: predicts used car prices using the saved Lab 06 multiple linear regression model.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # For this classroom demo. Restrict this to your deployed UI domain in production.
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = None
metadata = {}
OPTIONS = {
    "models": ["Mehran VXR", "Alto", "Cultus VXR", "City IVTEC", "Civic", "Corolla GLI"],
    "fuels": ["Petrol", "CNG"],
    "minimum_year": 2005,
    "maximum_year": 2018,
    "maximum_km": 300000,
    "reference_year": REFERENCE_YEAR,
}

@app.on_event("startup")
def load_saved_model():
    global model, metadata
    if not MODEL_PATH.exists():
        raise RuntimeError(
            "Saved model not found. Run `python train_model.py` from the project folder first."
        )
    model = joblib.load(MODEL_PATH)  # Load only the trusted model file created by this project.
    meta_path = MODEL_DIR / "metadata.json"
    if meta_path.exists():
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))

class CarInput(BaseModel):
    model: str = Field(..., description="Car model from /options")
    year: int = Field(..., ge=2005, le=2018)
    km_driven: float = Field(..., gt=0, le=300000)
    fuel: str = Field(..., description="Petrol or CNG")

@app.get("/")
def home():
    return {"message": "DriveWise AI is running", "website": "/ui/", "docs": "/docs"}

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}

@app.get("/options")
def options():
    return OPTIONS

@app.post("/predict")
def predict(car: CarInput):
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    if car.model not in OPTIONS["models"]:
        raise HTTPException(status_code=400, detail=f"Unsupported model. Choose from: {OPTIONS['models']}")
    fuel_raw = car.fuel.strip().lower()
    fuel = "CNG" if fuel_raw == "cng" else ("Petrol" if fuel_raw == "petrol" else car.fuel.strip().title())
    if fuel not in OPTIONS["fuels"]:
        raise HTTPException(status_code=400, detail="Fuel must be Petrol or CNG.")

    age = REFERENCE_YEAR - car.year
    km_k = car.km_driven / 1000.0
    cng = 1 if fuel == "CNG" else 0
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

    # This is a model estimate, not a guaranteed market price.
    return {
        "estimated_price_lakh": round(estimate_lakh, 2),
        "estimated_price_pkr": round(estimate_lakh * 100000),
        "currency": "PKR",
        "unit": "lakh",
        "car": {
            "model": car.model,
            "year": car.year,
            "km_driven": car.km_driven,
            "fuel": fuel,
            "age_used_for_model": age,
        },
        "warning": "This is an approximate estimate based on the training dataset, not a guaranteed selling price.",
    }

# Serve the website from the same FastAPI application.
app.mount("/ui", StaticFiles(directory=str(BASE_DIR / "ui"), html=True), name="ui")
