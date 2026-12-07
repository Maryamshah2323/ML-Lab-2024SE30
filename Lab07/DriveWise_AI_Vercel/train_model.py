"""Train the Lab 06 multiple-linear-regression model and save it for Lab 07."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
import joblib
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "pakistan_used_cars_clean.csv"
MODEL_DIR = BASE_DIR / "saved-model"
REFERENCE_YEAR = 2025
TARGET_MODELS = ["Mehran VXR", "Alto", "Cultus VXR", "City IVTEC", "Civic", "Corolla GLI"]

def canonical_model(value):
    s = str(value).lower().strip()
    if "mehran" in s and "vxr" in s: return "Mehran VXR"
    if "alto" in s: return "Alto"
    if "cultus" in s and "vxr" in s: return "Cultus VXR"
    if "city" in s and ("ivtec" in s or "i-vtec" in s or "iv vtec" in s): return "City IVTEC"
    if "civic" in s: return "Civic"
    if "corolla" in s and "gli" in s: return "Corolla GLI"
    return None

def main():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")
    raw = pd.read_csv(DATA_FILE)
    required = ["Model", "Year", "KMs Driven", "Fuel", "Price"]
    missing = [c for c in required if c not in raw.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")

    cars = raw.copy()
    cars["Model_clean"] = cars["Model"].astype(str).str.strip()
    cars["Fuel_clean"] = cars["Fuel"].astype(str).str.strip().str.lower()
    cars["Year_num"] = pd.to_numeric(cars["Year"], errors="coerce")
    cars["KM_num"] = pd.to_numeric(
        cars["KMs Driven"].astype(str).str.replace(",", "", regex=False)
        .str.extract(r"(\d+(?:\.\d+)?)")[0], errors="coerce")
    cars["Price_num"] = pd.to_numeric(
        cars["Price"].astype(str).str.replace(",", "", regex=False)
        .str.extract(r"(\d+(?:\.\d+)?)")[0], errors="coerce")
    if cars["Price_num"].median() > 1000:
        cars["Price_lakh"] = cars["Price_num"] / 100000
    else:
        cars["Price_lakh"] = cars["Price_num"]

    cars["Age"] = REFERENCE_YEAR - cars["Year_num"]
    cars["KM_k"] = cars["KM_num"] / 1000
    cars["CNG"] = (cars["Fuel_clean"] == "cng").astype(int)

    valid = cars[
        cars["Year_num"].between(2005, 2018)
        & cars["Fuel_clean"].isin(["petrol", "cng"])
        & cars["Price_lakh"].notna()
        & cars["Age"].notna()
        & cars["KM_num"].notna()
    ].copy()

    # Match Lab 06: when a cash subset exists, use it.
    payment_col = next((c for c in ["Price Type", "Payment Type", "Sale Type", "Transaction Type"] if c in valid.columns), None)
    if payment_col is not None:
        cash_mask = valid[payment_col].astype(str).str.lower().str.contains("cash", na=False)
        if cash_mask.any():
            valid = valid[cash_mask].copy()

    valid["Model"] = valid["Model_clean"].apply(canonical_model)
    six_cars = valid[valid["Model"].isin(TARGET_MODELS)].copy()
    if len(six_cars) < 10:
        raise ValueError(f"Not enough matching cars after Lab 06 filtering: {len(six_cars)}")

    X = six_cars[["Age", "KM_k", "CNG", "Model"]].copy()
    y = six_cars["Price_lakh"].astype(float)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    # OneHotEncoder(drop='first') reproduces pandas get_dummies(drop_first=True)
    # while preserving a reusable, self-contained preprocessing + model pipeline.
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", "passthrough", ["Age", "KM_k", "CNG"]),
            ("model", OneHotEncoder(drop="first", handle_unknown="ignore"), ["Model"]),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("regression", LinearRegression()),
    ])
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(pipeline, MODEL_DIR / "model.joblib")
    metrics = {
        "training_rows": int(len(X_train)),
        "testing_rows": int(len(X_test)),
        "total_filtered_rows": int(len(six_cars)),
        "mae_lakh": float(mean_absolute_error(y_test, predictions)),
        "rmse_lakh": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "r2": float(r2_score(y_test, predictions)),
        "reference_year": REFERENCE_YEAR,
        "target_models": TARGET_MODELS,
    }
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    metadata = {
        "project": "Pakistan Used Cars Price Predictor",
        "model": "Multiple Linear Regression",
        "source_dataset": DATA_FILE.name,
        "target": "Price_lakh",
        "features": ["Age", "KM_k", "CNG", "Model"],
        "reference_year": REFERENCE_YEAR,
        "currency": "PKR",
        "price_unit": "lakh PKR",
        "scikit_learn_version": sklearn.__version__,
    }
    (MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    schema = {
        "year": {"type": "integer", "minimum": 2005, "maximum": 2018},
        "km_driven": {"type": "number", "minimum": 1, "maximum": 300000},
        "fuel": ["Petrol", "CNG"],
        "model": TARGET_MODELS,
    }
    (MODEL_DIR / "input_schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")
    print("Model saved:", MODEL_DIR / "model.joblib")
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
