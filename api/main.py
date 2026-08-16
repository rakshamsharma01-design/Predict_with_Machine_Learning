"""
main.py

Real-time inference API for the customer churn model.

Run locally:
    uvicorn api.main:app --host 0.0.0.0 --port 8000

Endpoints:
    GET  /health           -> liveness check
    POST /predict           -> single customer churn prediction
"""

import json
import logging
import os
import time
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(THIS_DIR, "..", "model", "churn_model.pkl")
FEATURES_PATH = os.path.join(THIS_DIR, "..", "model", "feature_columns.json")
LOG_DIR = os.path.join(THIS_DIR, "..", "monitoring", "logs")
os.makedirs(LOG_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(os.path.join(LOG_DIR, "api.log")),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("churn_api")

app = FastAPI(title="Customer Churn Prediction API", version="1.0.0")

model = None
feature_columns = None


@app.on_event("startup")
def load_model():
    global model, feature_columns
    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(
            f"Model file not found at {MODEL_PATH}. Run model/train_model.py first."
        )
    model = joblib.load(MODEL_PATH)
    with open(FEATURES_PATH) as f:
        feature_columns = json.load(f)
    logger.info("Model and feature columns loaded successfully.")


# ---------------------------------------------------------------------------
# Request / response schemas
# ---------------------------------------------------------------------------


class CustomerFeatures(BaseModel):
    customer_id: str = Field(..., description="Identifier for logging purposes")
    SeniorCitizen: int = Field(..., ge=0, le=1)
    tenure_robust: float
    MonthlyCharges_robust: float
    TotalCharges_robust: float
    InternetService_ordinal: float
    avg_monthly_spend: float
    contract_length_months: int
    num_addon_services: int
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]


class PredictionResponse(BaseModel):
    customer_id: str
    churn_prediction: Literal["Yes", "No"]
    churn_probability: float
    model_version: str = "rf_v1"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def encode_customer(payload: CustomerFeatures) -> pd.DataFrame:
    """Turn one incoming request into the exact one-hot row the model expects."""
    raw = payload.model_dump(exclude={"customer_id"})
    row = pd.DataFrame([raw])
    row = pd.get_dummies(row, columns=["Contract", "PaymentMethod"])

    # Reindex to the training-time column order; any dummy columns not
    # present for this single row (e.g. dropped baseline categories, or
    # categories not hit by this one row) are filled with 0.
    row = row.reindex(columns=feature_columns, fill_value=0)
    return row


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: CustomerFeatures):
    start = time.time()
    try:
        X = encode_customer(payload)
        proba = float(model.predict_proba(X)[0][1])
        pred = "Yes" if proba >= 0.5 else "No"

        elapsed_ms = round((time.time() - start) * 1000, 2)
        logger.info(
            f"customer_id={payload.customer_id} prediction={pred} "
            f"probability={proba:.4f} latency_ms={elapsed_ms}"
        )

        return PredictionResponse(
            customer_id=payload.customer_id,
            churn_prediction=pred,
            churn_probability=round(proba, 4),
        )
    except Exception as exc:
        logger.error(f"customer_id={payload.customer_id} ERROR: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))
