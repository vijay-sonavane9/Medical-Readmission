# 🏥 Hospital Readmission Risk Prediction

![Python](https://img.shields.io/badge/python-3.11-blue)
![License](https://img.shields.io/badge/license-MIT-green)

An end-to-end machine learning system that predicts a patient's risk of
**unplanned readmission within 30 days** of discharge — with calibrated
probabilities, per-patient explanations, and a fairness audit.

> Built as decision **support** for care teams. This is not a medical device
> and does not provide clinical advice.

---

## 🎯 Problem

Hospitals are penalised (e.g. under the US CMS Hospital Readmissions Reduction
Program) when too many patients return within 30 days. Many of these
readmissions are preventable with targeted follow-up. The goal: at discharge,
flag high-risk patients — and explain *why* — so staff can intervene
(follow-up calls, medication review, home care).

## 📦 Dataset

UCI **"Diabetes 130-US hospitals (1999–2008)"** — ~101,766 encounters, 50
features. Download `diabetic_data.csv` from
[UCI](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008)
and place it at `data/diabetic_data.csv`.

Target: `readmitted` → binarized to **readmitted within 30 days (1)** vs not (0).
Only ~11% of encounters are positive — a real class-imbalance problem.

## 🧠 Approach & key concepts

- **LightGBM** (gradient-boosted trees) — best-in-class on tabular data;
  handles missing values and categorical features natively.
- **Class imbalance** — `scale_pos_weight` weights the minority (readmitted)
  class; evaluated with **AUROC + AUPRC**, not accuracy.
- **Probability calibration** — isotonic regression so a "0.3 risk" really
  means ~30% — essential when staff triage by score.
- **Explainability (SHAP)** — global feature importance + exact per-patient
  contributions (via LightGBM's `pred_contrib`).
- **Fairness audit** — recall / false-negative rate across age, gender, and
  race groups, to surface uneven performance.
- **Honest cleaning** — drops encounters ending in death/hospice (they can't
  be readmitted → label leakage); groups ICD-9 primary diagnoses into clinical
  categories.

## 🏗️ Architecture

```
  UCI CSV ─► clean + feature engineering ─► 60/20/20 stratified split
                                                    │
                         MLflow ◄── LightGBM (class-weighted) + early stopping
                       (track runs)                 │
                                                    ▼
                                   isotonic calibration  ─►  SHAP + fairness
                                                    │
                                                    ▼
                              artifacts/model.joblib (+ metrics, fairness, plot)
                                                    │
              ┌──────────────────────────────────────┴───────────┐
              ▼  FastAPI /predict (risk + reasons)                ▼  Streamlit
          Docker ─► AWS / Render / Fly.io                 risk + fairness dashboard
```

## 📁 Project structure

```
readmission-risk/
├── src/
│   ├── data.py        # load, clean, feature engineering, splits
│   ├── model.py       # LightGBM + calibration + persistence + explanations
│   └── train.py       # train, calibrate, evaluate, SHAP, fairness, MLflow
├── api/
│   └── main.py        # FastAPI: /predict, /health
├── app.py             # Streamlit dashboard (risk + fairness)
├── tests/
│   └── test_inference.py
├── Dockerfile
├── requirements.txt
└── README.md
```

## 🚀 Quickstart

```bash
# 1. Setup
python -m venv .venv && .venv\Scripts\activate     # Windows
pip install -r requirements.txt

# 2. Put the dataset at data/diabetic_data.csv (see Dataset above)

# 3. Train (logs to MLflow, writes artifacts/)
python src/train.py --data data/diabetic_data.csv

# 4. Serve the API
uvicorn api.main:app --port 8000        # http://localhost:8000/docs

# 5. Launch the dashboard (separate terminal)
streamlit run app.py

# View experiments
mlflow ui
```

## 🧪 Tests

```bash
pytest -q
```
Tests cover feature engineering, frame building, risk banding, and the API
contract — and run **without a trained model**, so CI passes from day one.

## 📊 Results

Trained on the full dataset (99,340 encounters after cleaning; 60/20/20 split):

| Metric | Value |
|---|---|
| AUROC | **0.662** |
| AUPRC | 0.203 |
| Recall (readmit) | 0.632 |
| Precision | 0.169 |
| Decision threshold | 0.12 |

The decision threshold is **selected on the validation set** (maximizing
Youden's J), not fixed at 0.5 — appropriate for a calibrated, imbalanced
screening problem. At this operating point the model catches ~63% of true
30-day readmissions, accepting low precision (missing a high-risk patient is
costlier than a false alarm).

> Readmission is genuinely hard to predict — published AUROC for this dataset
> sits around **0.65–0.70**, so ~0.66 is a solid, honest result (not an
> inflated one). SHAP and fairness outputs are saved to `artifacts/` and shown
> in the dashboard.

**Fairness finding:** recall is fairly even across gender (0.62 vs 0.64) and
most groups, but the "Other" race group shows notably lower recall (~0.49) —
the model misses more high-risk patients there. This is exactly the kind of
disparity the audit is meant to surface and flag for investigation.

## ☁️ Deployment

The image bundles the trained model, so train first, then:

```bash
docker build -t readmission-api .
docker run -p 8000:8000 readmission-api
```

Deploy the container to **AWS App Runner / ECS**, **Render**, **Railway**, or
**Fly.io** (connect the repo or push the image). Health check: `GET /health`.

> ⚠️ No authentication on the demo endpoint, and **never send real patient
> data (PHI)** to an unsecured service. Add auth, rate limiting, HTTPS, and
> appropriate compliance controls before any real use.

## ⚠️ Limitations & future work

- Decision support only — not a diagnostic/medical device.
- Single dataset (one disease cohort, 1999–2008); not representative of all
  hospitals. Retrain on local data before any deployment.
- Future: hyperparameter tuning (Optuna), threshold optimization for a target
  recall, MIMIC-IV for richer features, drift monitoring.

## 📝 Resume one-liner

> Hospital Readmission Risk — Built an end-to-end ML system predicting 30-day
> readmission (LightGBM on 100k+ encounters) with isotonic probability
> calibration, SHAP per-patient explanations, and a demographic fairness
> audit; served via FastAPI + Docker with a Streamlit decision-support
> dashboard.
