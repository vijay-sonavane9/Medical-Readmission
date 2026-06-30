"""
test_inference.py — Unit tests that run WITHOUT a trained model.

Covers the pure logic (feature engineering, frame building, risk banding) and
the API contract (validation, health, error handling) so CI stays green even
before any training.

Run:  pytest -q
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import data as D  # noqa: E402
import model as M  # noqa: E402
from api.main import app  # noqa: E402

client = TestClient(app)


# --------------------------------------------------------------------------
# Feature engineering / data logic
# --------------------------------------------------------------------------
def test_categorize_diagnosis_buckets():
    assert D.categorize_diagnosis("250.83") == "Diabetes"
    assert D.categorize_diagnosis("410") == "Circulatory"
    assert D.categorize_diagnosis("V45") == "Other"
    assert pd.isna(D.categorize_diagnosis(np.nan))


def test_load_and_engineer_creates_target_and_features(tmp_path):
    raw = pd.DataFrame(
        {
            "encounter_id": [1, 2],
            "patient_nbr": [10, 20],
            "weight": ["?", "?"],
            "payer_code": ["?", "?"],
            "medical_specialty": ["?", "?"],
            "gender": ["Female", "Male"],
            "discharge_disposition_id": [1, 11],  # row 2 = expired -> dropped
            "admission_type_id": [1, 2],
            "admission_source_id": [7, 7],
            "number_outpatient": [1, 0],
            "number_emergency": [2, 0],
            "number_inpatient": [3, 0],
            "diag_1": ["250.1", "410"],
            "diag_2": ["401", "428"],
            "diag_3": ["272", "250"],
            "readmitted": ["<30", "NO"],
        }
    )
    csv = tmp_path / "raw.csv"
    raw.to_csv(csv, index=False)

    df = D.load_and_engineer(str(csv))
    assert len(df) == 1                       # expired row removed
    assert df["target"].iloc[0] == 1          # '<30' -> 1
    assert df["total_prior_visits"].iloc[0] == 6   # 1+2+3
    assert df["diag_1"].iloc[0] == "Diabetes"      # 250.1 grouped
    assert "encounter_id" not in df.columns        # identifier dropped


# --------------------------------------------------------------------------
# Model helpers
# --------------------------------------------------------------------------
def test_make_frame_fills_missing_and_restores_categories():
    feature_names = ["age", "num_medications"]
    category_map = {"age": ["[60-70)", "[70-80)"]}
    df = M.make_frame({"age": "[70-80)"}, feature_names, category_map)

    assert list(df.columns) == feature_names
    assert str(df["age"].dtype) == "category"
    assert df["age"].iloc[0] == "[70-80)"
    assert pd.isna(df["num_medications"].iloc[0])   # missing -> NaN


def test_risk_band_thresholds():
    assert M.risk_band(0.05) == "Low"
    assert M.risk_band(0.20) == "Moderate"
    assert M.risk_band(0.50) == "High"


# --------------------------------------------------------------------------
# API contract
# --------------------------------------------------------------------------
def test_root_and_health():
    assert client.get("/").status_code == 200
    assert client.get("/health").json()["status"] in {"ok", "model_not_loaded"}


def test_predict_with_model_or_503():
    from api.main import _artifacts

    resp = client.post("/predict", json={"age": "[70-80)", "num_medications": 18})
    if _artifacts is None:
        assert resp.status_code == 503        # not trained yet
    else:
        body = resp.json()
        assert 0.0 <= body["readmission_risk"] <= 1.0
        assert body["risk_band"] in {"Low", "Moderate", "High"}
        assert len(body["top_factors"]) <= 5
