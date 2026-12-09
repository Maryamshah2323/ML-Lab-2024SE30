"""Train and save the DriveWise AI model using the supplied Lab 06 data/code."""
from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from feature_engineering import CarFeatureBuilder, FEATURE_COLUMNS, MODEL_CATEGORIES

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "pakistan_used_cars_clean.csv"
MODEL_DIR = ROOT / "saved-model"
RANDOM_STATE = 42
TEST_SIZE = 0.20
POPULAR_MODELS = MODEL_CATEGORIES


def prepare_data(path: Path) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    raw = pd.read_csv(path)
    required = ["Model", "Price", "Year", "KMs Driven", "Fuel", "Transaction Type"]
    missing = [c for c in required if c not in raw.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    cars = raw.copy()
    for col in ["Price", "Year", "KMs Driven"]:
        cars[col] = pd.to_numeric(cars[col], errors="coerce")

    # Same rupees-to-lakh conversion used in Lab 06.
    if cars["Price"].median(skipna=True) > 1000:
        cars["Price"] = cars["Price"] / 100000.0

    cars["Age"] = 2020 - cars["Year"]
    cars["KM_k"] = cars["KMs Driven"] / 1000.0
    cars["Fuel"] = cars["Fuel"].astype(str).str.strip().str.title()
    cars["Model"] = cars["Model"].astype(str).str.strip()
    cars = cars.replace([np.inf, -np.inf], np.nan)
    cars = cars.dropna(subset=["Model", "Price", "Year", "KMs Driven", "Age", "KM_k", "Fuel"])
    cars = cars[(cars["Price"] > 0) & cars["Year"].between(1900, 2020) & (cars["KMs Driven"] > 0)]

    # Lab 06 Task 4: six named models, years 2005–2018, Petrol/CNG and Cash ads.
    six = cars[cars["Model"].isin(POPULAR_MODELS)].copy()
    six = six[six["Year"].between(2005, 2018)]
    six = six[six["Fuel"].isin(["Petrol", "Cng"])]
    cash_mask = raw["Transaction Type"].astype(str).str.lower().str.contains("cash", na=False)
    six = six.loc[cash_mask.reindex(six.index, fill_value=False)].copy()

    if six.empty:
        raise ValueError("No training rows remain after the Lab 06 filters.")

    # The exact Civic label has no rows in this filtered dataset. Keep the
    # category in the feature schema for reproducibility, but do not expose it
    # as a supported prediction option (Lab 07 says not to claim support where
    # the training data has no examples).
    raw_X = six[["Model", "Year", "KMs Driven", "Fuel"]].copy()
    y = six["Price"].astype(float).copy()
    audit = six.copy()
    return raw_X, y, audit


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    X, y, audit = prepare_data(DATA_PATH)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    pipeline = Pipeline([
        ("feature_builder", CarFeatureBuilder()),
        ("regressor", LinearRegression()),
    ])
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    metrics = {
        "test_rows": int(len(X_test)),
        "train_rows": int(len(X_train)),
        "mae_lakh": float(mean_absolute_error(y_test, predictions)),
        "rmse_lakh": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "r2": float(r2_score(y_test, predictions)),
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "target": "Price in lakh PKR",
    }
    counts = audit.groupby(["Model", "Fuel"], observed=False).size().unstack(fill_value=0)
    supported_models = []
    for model in POPULAR_MODELS:
        n = int((audit["Model"] == model).sum())
        if n:
            supported_models.append({
                "model": model,
                "brand": str(audit.loc[audit["Model"] == model, "Brand"].mode().iloc[0])
                    if "Brand" in audit.columns else "",
                "training_rows": n,
                "fuel_types": sorted(audit.loc[audit["Model"] == model, "Fuel"].unique().tolist()),
            })

    joblib.dump(pipeline, MODEL_DIR / "model.joblib", compress=3)
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    schema = {
        "raw_input_fields": {
            "model": {"type": "string", "allowed": [x["model"] for x in supported_models]},
            "year": {"type": "integer", "minimum": 2005, "maximum": 2018},
            "km": {"type": "integer", "minimum": int(audit["KMs Driven"].min()), "maximum": int(audit["KMs Driven"].max())},
            "fuel": {"type": "string", "allowed": ["Petrol", "CNG"]},
        },
        "derived_feature_columns": FEATURE_COLUMNS,
        "age_formula": "2020 - year (as specified in Lab 06 notebook)",
        "km_formula": "km / 1000",
        "fuel_encoding": "CNG=1, Petrol=0",
        "model_encoding": "One-hot encoding in Lab 06 category order; Mehran VXR is the code-level baseline.",
    }
    (MODEL_DIR / "input_schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")
    metadata = {
        "project": "DriveWise AI",
        "model_name": "Lab 06 Multiple Linear Regression",
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_dataset": "pakistan_used_cars_clean.csv",
        "source_dataset_rows": 20484,
        "training_rows_after_lab06_filters": int(len(audit)),
        "supported_models": supported_models,
        "unavailable_models": [{
            "model": "Civic",
            "reason": "No exact 'Civic' model rows remained after the Lab 06 year/fuel/cash filters. Similar labels such as Civic VTi are not silently merged."
        }],
        "year_range": [2005, 2018],
        "km_range": [int(audit["KMs Driven"].min()), int(audit["KMs Driven"].max())],
        "fuel_types": ["Petrol", "CNG"],
        "target_unit": "lakh PKR",
        "training_code": "train_model.py",
        "feature_columns": FEATURE_COLUMNS,
        "category_order": POPULAR_MODELS,
        "code_level_baseline": "Mehran VXR (first category; drop_first=True)",
        "python_version": platform.python_version(),
        "scikit_learn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "joblib_version": joblib.__version__,
    }
    (MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps({"metrics": metrics, "supported_models": supported_models}, indent=2))


if __name__ == "__main__":
    main()
