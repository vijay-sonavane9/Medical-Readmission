"""
app.py — Streamlit decision-support dashboard.

Two views:
  1. Patient risk — enter key encounter details, get a calibrated 30-day
     readmission risk, a triage band, and the top factors driving it.
  2. Fairness audit — model performance across demographic groups, plus the
     global SHAP feature-importance chart.

Loads the trained artifacts directly (single process), so you only need:
    streamlit run app.py
(after training: python src/train.py --data data/diabetic_data.csv)

This is a demo decision-support tool, not a medical device. It supports — does
not replace — clinical judgement.
"""

from __future__ import annotations

import json
import os
import sys

import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
import model as M  # noqa: E402

MODEL_PATH = os.getenv("MODEL_PATH", "artifacts/model.joblib")
FAIRNESS_PATH = "artifacts/fairness.json"
SHAP_PATH = "artifacts/shap_summary.png"

AGE_BRACKETS = [
    "[0-10)", "[10-20)", "[20-30)", "[30-40)", "[40-50)",
    "[50-60)", "[60-70)", "[70-80)", "[80-90)", "[90-100)",
]

st.set_page_config(page_title="Readmission Risk", page_icon="🏥", layout="centered")
st.title("🏥 Hospital Readmission Risk")
st.caption(
    "Estimates 30-day readmission risk to help care teams target follow-up. "
    "Decision support only — not a medical device."
)

if not os.path.exists(MODEL_PATH):
    st.error(
        f"No trained model at {MODEL_PATH}. Train first:\n\n"
        "`python src/train.py --data data/diabetic_data.csv`"
    )
    st.stop()

artifacts = M.load_artifacts(MODEL_PATH)

tab_risk, tab_fairness = st.tabs(["Patient risk", "Model & fairness"])

with tab_risk:
    st.subheader("Patient encounter")
    c1, c2 = st.columns(2)
    with c1:
        age = st.selectbox("Age", AGE_BRACKETS, index=7)
        gender = st.selectbox("Gender", ["Female", "Male"])
        time_in_hospital = st.slider("Days in hospital", 1, 14, 5)
        num_medications = st.slider("Number of medications", 1, 81, 16)
        number_diagnoses = st.slider("Number of diagnoses", 1, 16, 9)
    with c2:
        number_inpatient = st.slider("Prior inpatient visits", 0, 12, 1)
        number_emergency = st.slider("Prior emergency visits", 0, 12, 0)
        number_outpatient = st.slider("Prior outpatient visits", 0, 12, 0)
        num_lab_procedures = st.slider("Lab procedures", 1, 120, 44)
        insulin = st.selectbox("Insulin", ["No", "Steady", "Up", "Down"])

    record = {
        "age": age,
        "gender": gender,
        "time_in_hospital": time_in_hospital,
        "num_medications": num_medications,
        "number_diagnoses": number_diagnoses,
        "number_inpatient": number_inpatient,
        "number_emergency": number_emergency,
        "number_outpatient": number_outpatient,
        "num_lab_procedures": num_lab_procedures,
        "insulin": insulin,
        "total_prior_visits": number_inpatient + number_emergency + number_outpatient,
    }

    if st.button("Assess risk", type="primary"):
        prob = float(M.predict_risk(artifacts, record)[0])
        band = M.risk_band(prob)
        color = {"High": "🔴", "Moderate": "🟠", "Low": "🟢"}[band]

        st.metric("30-day readmission risk", f"{prob * 100:.1f}%")
        st.write(f"### {color} {band} risk")

        st.subheader("Top factors")
        for f in M.explain_record(artifacts, record, top_k=5):
            arrow = "⬆️" if f["impact"] > 0 else "⬇️"
            st.write(
                f"- {arrow} **{f['feature']}** = {f['value']} "
                f"({f['direction']})"
            )

with tab_fairness:
    st.subheader("Test-set performance")
    st.json(artifacts["metrics"])

    if os.path.exists(FAIRNESS_PATH):
        st.subheader("Fairness audit (recall by group)")
        with open(FAIRNESS_PATH) as f:
            st.json(json.load(f))
        st.caption(
            "Large recall gaps between groups indicate the model misses "
            "high-risk patients unevenly — a bias signal to investigate."
        )

    if os.path.exists(SHAP_PATH):
        st.subheader("What drives readmission (global SHAP)")
        st.image(SHAP_PATH, use_column_width=True)
