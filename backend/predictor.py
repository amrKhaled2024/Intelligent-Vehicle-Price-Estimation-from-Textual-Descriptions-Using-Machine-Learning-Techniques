"""
Load the trained scikit-learn regression model and run inference.
All artefacts are loaded once at import time.
"""

import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# Resolve relative to this file so it works regardless of working directory
_default_models = str(Path(__file__).resolve().parent.parent / "models")
MODELS_DIR = Path(os.getenv("MODELS_DIR", _default_models)).resolve()

# ── Load artefacts once ─────────────────────────────────────────────────────
_model    = joblib.load(MODELS_DIR / "price_predictor.joblib")
_scaler   = joblib.load(MODELS_DIR / "scaler_reg.joblib")
_encoders: dict = joblib.load(MODELS_DIR / "label_encoders.joblib")
_features: list = joblib.load(MODELS_DIR / "feature_columns.joblib")


def predict_price(features: dict) -> dict:
    """
    Predict the market price for a car.

    Parameters
    ----------
    features : dict
        Keys matching the training columns with *raw* (un-encoded) values.
        Missing keys fall back to safe defaults.

    Returns
    -------
    dict with keys: predicted_price, price_min, price_max  (all in EGP)
    """
    row: dict = {}
    for col in _features:
        val = features.get(col)
        if col in _encoders:
            le = _encoders[col]
            str_val = str(val) if val is not None else ""
            if str_val in le.classes_:
                encoded = int(le.transform([str_val])[0])
            else:
                encoded = 0  # fallback to first class
            row[col] = encoded
        else:
            try:
                row[col] = float(val) if val is not None else 0.0
            except (TypeError, ValueError):
                row[col] = 0.0

    X = pd.DataFrame([row])[_features]
    X_scaled = _scaler.transform(X)
    price = float(_model.predict(X_scaled)[0])

    return {
        "predicted_price": round(price, -3),         # nearest 1 000 EGP
        "price_min":       round(price * 0.82, -3),  # ~18 % lower band
        "price_max":       round(price * 1.18, -3),  # ~18 % upper band
    }
