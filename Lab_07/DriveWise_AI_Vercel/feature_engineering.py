"""Feature engineering that matches the supplied Lab 06 notebook."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# The category order is copied from the Lab 06 notebook. With drop_first=True,
# Mehran VXR is the reference category in the executable code.
MODEL_CATEGORIES = [
    "Mehran VXR",
    "Alto",
    "Cultus VXR",
    "City IVTEC",
    "Civic",
    "Corolla GLI",
]
FEATURE_COLUMNS = [
    "Age",
    "KM_k",
    "CNG",
    "Model_Alto",
    "Model_Cultus VXR",
    "Model_City IVTEC",
    "Model_Civic",
    "Model_Corolla GLI",
]


class CarFeatureBuilder(BaseEstimator, TransformerMixin):
    """Convert raw car fields to the exact Lab 06 multiple-regression columns."""

    def fit(self, X, y=None):
        required = {"Model", "Year", "KMs Driven", "Fuel"}
        missing = required.difference(getattr(X, "columns", []))
        if missing:
            raise ValueError(f"Missing input columns: {sorted(missing)}")
        return self

    def transform(self, X):
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=["Model", "Year", "KMs Driven", "Fuel"])
        model = X["Model"].astype(str).str.strip()
        year = pd.to_numeric(X["Year"], errors="raise").astype(float)
        km = pd.to_numeric(X["KMs Driven"], errors="raise").astype(float)
        fuel = X["Fuel"].astype(str).str.strip().str.lower()

        values = {
            "Age": 2020.0 - year,
            "KM_k": km / 1000.0,
            "CNG": (fuel == "cng").astype(int),
        }
        for category in MODEL_CATEGORIES[1:]:
            values[f"Model_{category}"] = (model == category).astype(int)
        frame = pd.DataFrame(values, index=X.index)
        return frame[FEATURE_COLUMNS].to_numpy(dtype=float)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(FEATURE_COLUMNS, dtype=object)
