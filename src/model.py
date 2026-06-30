"""
model.py — LightGBM estimator, persistence, prediction, and explanations.

Design choices
--------------
* **LightGBM** for the classifier: best-in-class on tabular data, and it
  handles missing values (NaN) and categorical features natively, which keeps
  preprocessing minimal.
* **Class imbalance** handled via ``scale_pos_weight`` (~11% positive rate).
* **Calibration**: the raw model is wrapped in isotonic calibration in
  train.py so the output is a trustworthy *probability* (important when staff
  triage by risk).
* **Per-patient reasons**: LightGBM's native ``pred_contrib`` returns exact
  SHAP values per feature — no extra dependency needed at serving time.
"""

from __future__ import annotations

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

SEED = 42


def build_estimator(scale_pos_weight: float) -> lgb.LGBMClassifier:
    """A sensible-default LightGBM classifier (no heavy tuning needed)."""
    return lgb.LGBMClassifier(
        n_estimators=400,
        learning_rate=0.03,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        random_state=SEED,
        n_jobs=-1,
        verbose=-1,
    )


def make_frame(records, feature_names: list[str], category_map: dict) -> pd.DataFrame:
    """Build a model-ready DataFrame from raw record dict(s).

    Ensures every training feature is present (missing -> NaN) and restores the
    exact category dtypes/levels seen during training, so inference matches.
    """
    if isinstance(records, dict):
        records = [records]
    df = pd.DataFrame(list(records))

    for col in feature_names:
        if col not in df.columns:
            df[col] = np.nan
    df = df[feature_names]

    for col in feature_names:
        if col in category_map:
            df[col] = pd.Categorical(df[col], categories=category_map[col])
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def save_artifacts(path, calibrated, base, feature_names, category_map, metrics):
    """Persist everything the API/UI needs in a single file."""
    joblib.dump(
        {
            "calibrated": calibrated,      # probability model (predict_proba)
            "base": base,                  # raw LGBM (for contributions)
            "feature_names": feature_names,
            "category_map": category_map,
            "metrics": metrics,
        },
        path,
    )


def load_artifacts(path):
    return joblib.load(path)


def predict_risk(artifacts, records) -> np.ndarray:
    """Return calibrated readmission probabilities for record dict(s)."""
    df = make_frame(records, artifacts["feature_names"], artifacts["category_map"])
    return artifacts["calibrated"].predict_proba(df)[:, 1]


def _clean(value):
    """Make a cell value JSON-serializable."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def explain_record(artifacts, record: dict, top_k: int = 5) -> list[dict]:
    """Top-k feature contributions (SHAP values) for a single patient.

    Uses LightGBM's exact ``pred_contrib``. Positive impact = pushes risk up.
    """
    df = make_frame(record, artifacts["feature_names"], artifacts["category_map"])
    contrib = np.asarray(artifacts["base"].predict(df, pred_contrib=True))[0][:-1]
    feats = artifacts["feature_names"]
    values = df.iloc[0].tolist()
    order = np.argsort(np.abs(contrib))[::-1][:top_k]
    return [
        {
            "feature": feats[i],
            "value": _clean(values[i]),
            "impact": round(float(contrib[i]), 4),
            "direction": "increases risk" if contrib[i] > 0 else "decreases risk",
        }
        for i in order
    ]


def risk_band(prob: float) -> str:
    """Bucket a probability into a triage band (base rate ~11%)."""
    if prob >= 0.30:
        return "High"
    if prob >= 0.10:
        return "Moderate"
    return "Low"
