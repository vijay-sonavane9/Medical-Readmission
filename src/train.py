"""
train.py — Train, calibrate, evaluate, explain, and audit the model.

Pipeline
--------
1. Load + engineer data, stratified 60/20/20 split.
2. Fit LightGBM with class weighting + early stopping on the val set.
3. Isotonic-calibrate probabilities on the val set.
4. Evaluate on the held-out test set: AUROC, AUPRC, precision/recall.
5. Global SHAP summary (which features drive readmission overall).
6. Fairness audit: recall / false-negative rate across demographic groups.
7. Log everything to MLflow and persist artifacts for serving.

Usage
-----
    python src/train.py --data data/diabetic_data.csv
"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import shap
from lightgbm import early_stopping, log_evaluation
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from data import get_splits, load_and_engineer, prepare
from model import build_estimator, save_artifacts

ARTIFACT_DIR = "artifacts"
MODEL_PATH = os.path.join(ARTIFACT_DIR, "model.joblib")
METRICS_PATH = os.path.join(ARTIFACT_DIR, "metrics.json")
FAIRNESS_PATH = os.path.join(ARTIFACT_DIR, "fairness.json")
SHAP_PATH = os.path.join(ARTIFACT_DIR, "shap_summary.png")
SENSITIVE = ["race", "gender", "age"]


def fairness_audit(X_test, y_test, y_pred, cols) -> dict:
    """Recall (TPR) and false-negative rate per group of each sensitive feature.

    Large gaps between groups are a bias red flag worth reporting honestly.
    """
    audit: dict = {}
    y_test = np.asarray(y_test)
    for col in cols:
        groups = {}
        series = X_test[col].astype("object")
        for grp in series.dropna().unique():
            mask = (series == grp).to_numpy()
            pos = y_test[mask] == 1
            n_pos = int(pos.sum())
            if n_pos == 0:
                continue
            tp = int(((y_pred[mask] == 1) & pos).sum())
            recall = tp / n_pos
            groups[str(grp)] = {
                "n": int(mask.sum()),
                "recall": round(recall, 3),
                "false_negative_rate": round(1 - recall, 3),
            }
        audit[col] = groups
    return audit


def global_shap(base_model, X_sample) -> None:
    """Save a global SHAP feature-importance bar chart."""
    explainer = shap.TreeExplainer(base_model)
    sv = explainer.shap_values(X_sample)
    if isinstance(sv, list):  # binary -> [class0, class1]
        sv = sv[1]
    plt.figure()
    shap.summary_plot(sv, X_sample, plot_type="bar", max_display=15, show=False)
    plt.tight_layout()
    plt.savefig(SHAP_PATH, dpi=120, bbox_inches="tight")
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train readmission risk model")
    parser.add_argument("--data", default="data/diabetic_data.csv")
    parser.add_argument("--experiment", default="readmission-risk")
    args = parser.parse_args()

    os.makedirs(ARTIFACT_DIR, exist_ok=True)

    df = load_and_engineer(args.data)
    X, y, _ = prepare(df)
    category_map = {
        c: list(X[c].cat.categories) for c in X.columns if str(X[c].dtype) == "category"
    }
    X_tr, X_val, X_test, y_tr, y_val, y_test = get_splits(X, y)
    print(f"Train {len(X_tr):,} | Val {len(X_val):,} | Test {len(X_test):,}")

    # Imbalance: weight the positive (minority) class.
    pos = int(y_tr.sum())
    neg = int(len(y_tr) - pos)
    scale_pos_weight = neg / max(pos, 1)

    mlflow.set_experiment(args.experiment)
    with mlflow.start_run():
        mlflow.log_params(
            {
                "model": "LightGBM",
                "n_estimators": 400,
                "learning_rate": 0.03,
                "scale_pos_weight": round(scale_pos_weight, 3),
                "n_features": X.shape[1],
                "positive_rate": round(float(y.mean()), 4),
            }
        )

        # ---- Fit with early stopping on the validation set ----
        base = build_estimator(scale_pos_weight)
        base.fit(
            X_tr,
            y_tr,
            eval_set=[(X_val, y_val)],
            eval_metric="auc",
            callbacks=[early_stopping(50, verbose=False), log_evaluation(0)],
        )

        # ---- Calibrate probabilities (isotonic) on the val set ----
        calibrated = CalibratedClassifierCV(base, method="isotonic", cv="prefit")
        calibrated.fit(X_val, y_val)

        # ---- Choose the decision threshold on the validation set ----
        # With calibrated probabilities on an imbalanced problem, 0.5 is the
        # wrong cutoff (almost nothing exceeds it). Pick the threshold that
        # maximizes Youden's J (TPR - FPR) — a standard, defensible choice for
        # a screening tool that should actually catch high-risk patients.
        proba_val = calibrated.predict_proba(X_val)[:, 1]
        fpr, tpr, thr = roc_curve(y_val, proba_val)
        threshold = float(thr[np.argmax(tpr - fpr)])

        # ---- Evaluate on the held-out test set ----
        proba = calibrated.predict_proba(X_test)[:, 1]
        y_pred = (proba >= threshold).astype(int)
        metrics = {
            "auroc": round(float(roc_auc_score(y_test, proba)), 4),
            "auprc": round(float(average_precision_score(y_test, proba)), 4),
            "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "precision": round(
                float(precision_score(y_test, y_pred, zero_division=0)), 4
            ),
            "threshold": round(threshold, 4),
        }
        mlflow.log_metrics(metrics)
        print("Test metrics:", metrics)

        # ---- Explainability: global SHAP summary ----
        sample = X_test.sample(min(2000, len(X_test)), random_state=42)
        global_shap(base, sample)
        mlflow.log_artifact(SHAP_PATH)

        # ---- Fairness audit ----
        fairness = fairness_audit(X_test, y_test, y_pred, SENSITIVE)
        with open(FAIRNESS_PATH, "w") as f:
            json.dump(fairness, f, indent=2)
        mlflow.log_artifact(FAIRNESS_PATH)

        # ---- Persist artifacts ----
        save_artifacts(
            MODEL_PATH, calibrated, base, list(X.columns), category_map, metrics
        )
        with open(METRICS_PATH, "w") as f:
            json.dump(metrics, f, indent=2)
        mlflow.log_artifact(METRICS_PATH)
        print(f"Saved model -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
