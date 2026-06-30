"""
main.py — FastAPI service for readmission risk scoring.

Endpoints
---------
    GET  /          -> banner
    GET  /health    -> model loaded? metrics
    POST /predict   -> patient features (JSON) -> risk + band + top reasons

Run:
    uvicorn api.main:app --reload --port 8000   # docs at /docs

Security note: this demo endpoint has **no authentication**. Add an API key,
rate limiting, and HTTPS before exposing it publicly — and never send real
PHI to an unsecured service.
"""

from __future__ import annotations

import os
import sys
from contextlib import asynccontextmanager

from fastapi import Body, FastAPI, HTTPException

# Make the shared `src/` modules importable regardless of launch directory.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import model as M  # noqa: E402

MODEL_PATH = os.getenv("MODEL_PATH", "artifacts/model.joblib")

_artifacts = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _artifacts
    if os.path.exists(MODEL_PATH):
        _artifacts = M.load_artifacts(MODEL_PATH)
        print(f"[startup] loaded model from {MODEL_PATH}")
    else:
        print(f"[startup] WARNING: no model at {MODEL_PATH}. Train it first.")
    yield


app = FastAPI(
    title="Hospital Readmission Risk API",
    description="Predict 30-day readmission risk with explanations.",
    version="1.0.0",
    lifespan=lifespan,
)

# A minimal example body for the /docs UI. Any subset of features works;
# anything omitted is treated as missing (LightGBM handles it).
EXAMPLE = {
    "race": "Caucasian",
    "gender": "Female",
    "age": "[70-80)",
    "time_in_hospital": 5,
    "num_lab_procedures": 45,
    "num_procedures": 1,
    "num_medications": 18,
    "number_outpatient": 0,
    "number_emergency": 1,
    "number_inpatient": 2,
    "number_diagnoses": 9,
    "total_prior_visits": 3,
    "diag_1": "Circulatory",
    "A1Cresult": ">8",
    "insulin": "Up",
    "change": "Ch",
    "diabetesMed": "Yes",
}


@app.get("/")
def root() -> dict:
    return {"service": "Hospital Readmission Risk API", "docs": "/docs"}


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok" if _artifacts is not None else "model_not_loaded",
        "metrics": _artifacts["metrics"] if _artifacts else None,
    }


@app.post("/predict")
def predict(record: dict = Body(..., examples=[EXAMPLE])) -> dict:
    """Score one patient encounter and explain the top risk drivers."""
    if _artifacts is None:
        raise HTTPException(status_code=503, detail="Model not loaded on server.")
    if not isinstance(record, dict) or not record:
        raise HTTPException(status_code=400, detail="Body must be a non-empty object.")

    prob = float(M.predict_risk(_artifacts, record)[0])
    return {
        "readmission_risk": round(prob, 4),
        "risk_band": M.risk_band(prob),
        "top_factors": M.explain_record(_artifacts, record, top_k=5),
    }
