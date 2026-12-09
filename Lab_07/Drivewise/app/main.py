from pathlib import Path
import json
import logging
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ConfigDict

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "car_price_model.joblib"
META_PATH = ROOT / "models" / "metadata.json"
STATIC_DIR = Path(__file__).resolve().parent / "static"
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("drivewise")

app = FastAPI(title="DriveWise AI", version="1.0.0",
              description="Pakistan used-car price estimation API")

try:
    MODEL = joblib.load(MODEL_PATH)
    META = json.loads(META_PATH.read_text(encoding="utf-8"))
    FEATURES = META["features"]
except Exception as exc:
    logger.exception("Could not load model assets")
    MODEL = None
    META = {}
    FEATURES = []

class CarInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    Brand: str = Field(min_length=1, max_length=80)
    Condition: str = Field(min_length=1, max_length=30)
    Fuel: str = Field(min_length=1, max_length=30)
    Model: str = Field(min_length=1, max_length=100)
    Registered_City: str = Field(min_length=1, max_length=100)
    Transaction_Type: str = Field(min_length=1, max_length=50)
    Year: int = Field(ge=1980, le=2035)
    KMs_Driven: float = Field(ge=0, le=2_000_000)

@app.get("/health")
def health():
    return {"status": "ok" if MODEL is not None else "error",
            "model_loaded": MODEL is not None,
            "model_name": META.get("model_name", "unavailable")}

@app.get("/options")
def get_options():
    if not META:
        raise HTTPException(status_code=503, detail="Model metadata is unavailable")
    return META["options"]

@app.post("/predict")
def predict(car: CarInput):
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Prediction model is not loaded. Check server logs.")
    row = {
        "Brand": car.Brand,
        "Condition": car.Condition,
        "Fuel": car.Fuel,
        "KMs Driven": car.KMs_Driven,
        "Model": car.Model,
        "Registered City": car.Registered_City,
        "Transaction Type": car.Transaction_Type,
        "Year": car.Year,
    }
    try:
        value = float(MODEL.predict(pd.DataFrame([row], columns=FEATURES))[0])
        value = max(0.0, value)
        return {
            "estimate_pkr": int(round(value)),
            "formatted_estimate": f"PKR {value:,.0f}",
            "currency": "PKR",
            "disclaimer": "Approximate machine-learning estimate, not a guaranteed market price.",
            "model_metrics": META.get("metrics_holdout", {})
        }
    except Exception:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Prediction failed. Please check the input and try again.")

@app.get("/")
def home():
    return FileResponse(STATIC_DIR / "index.html")

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
