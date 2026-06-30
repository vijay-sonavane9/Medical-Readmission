"""
data.py — Load, clean, and feature-engineer the UCI diabetes readmission data.

Dataset: "Diabetes 130-US hospitals (1999-2008)" — ~101,766 encounters.
Download `diabetic_data.csv` from:
  https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008
and place it at ``data/diabetic_data.csv``.

Target
------
``readmitted`` has values {'<30', '>30', 'NO'}. We predict the clinically
important case: **readmitted within 30 days** (1) vs not (0).

Key cleaning decisions (all defensible in an interview):
* Missing values are coded as '?'  -> treated as NaN (LightGBM handles NaN).
* Drop identifier / very-high-missing columns.
* Drop encounters where the patient died or went to hospice — they cannot be
  readmitted, so keeping them would leak the label.
* Group the primary diagnosis ICD-9 code into broad clinical categories.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
TARGET = "readmitted"

# Identifiers + columns with very high missingness — dropped.
DROP_COLS = ["encounter_id", "patient_nbr", "weight", "payer_code", "medical_specialty"]
# Extra diagnosis codes (we keep only the primary, grouped).
DROP_COLS += ["diag_2", "diag_3"]

# Discharge dispositions meaning expired / hospice — patient can't be readmitted.
DEATH_DISPOSITIONS = {11, 13, 14, 19, 20, 21}

# Coded IDs that are really categorical, not ordinal numbers.
ID_CATEGORICALS = ["admission_type_id", "discharge_disposition_id", "admission_source_id"]

# Numeric features (everything else object-typed becomes categorical).
NUMERIC = [
    "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
    "number_outpatient", "number_emergency", "number_inpatient",
    "number_diagnoses", "total_prior_visits",
]


def categorize_diagnosis(code) -> str | float:
    """Map an ICD-9 code to a broad clinical category (classic for this set)."""
    if pd.isna(code):
        return np.nan
    code = str(code)
    if code.startswith(("V", "E")):  # supplementary / external-cause codes
        return "Other"
    try:
        num = float(code)
    except ValueError:
        return "Other"
    if int(num) == 250:
        return "Diabetes"
    if 390 <= num <= 459 or num == 785:
        return "Circulatory"
    if 460 <= num <= 519 or num == 786:
        return "Respiratory"
    if 520 <= num <= 579 or num == 787:
        return "Digestive"
    if 800 <= num <= 999:
        return "Injury"
    if 710 <= num <= 739:
        return "Musculoskeletal"
    if 580 <= num <= 629 or num == 788:
        return "Genitourinary"
    if 140 <= num <= 239:
        return "Neoplasms"
    return "Other"


def load_and_engineer(csv_path: str) -> pd.DataFrame:
    """Load the raw CSV and return a cleaned, feature-engineered DataFrame."""
    df = pd.read_csv(csv_path, na_values="?")

    # Remove deaths/hospice (label leakage) and invalid gender rows.
    df = df[~df["discharge_disposition_id"].isin(DEATH_DISPOSITIONS)]
    df = df[df["gender"] != "Unknown/Invalid"]

    # Target: readmitted within 30 days.
    df["target"] = (df[TARGET] == "<30").astype(int)

    # Feature engineering.
    df["total_prior_visits"] = (
        df["number_outpatient"] + df["number_emergency"] + df["number_inpatient"]
    )
    df["diag_1"] = df["diag_1"].apply(categorize_diagnosis)

    df = df.drop(columns=DROP_COLS + [TARGET])
    return df.reset_index(drop=True)


def prepare(df: pd.DataFrame):
    """Split into X / y and cast categorical columns to pandas 'category'.

    Returns
    -------
    (X, y, categorical_cols)
    """
    y = df["target"]
    X = df.drop(columns=["target"])

    # Coded ID columns -> string so they're treated as categories.
    for col in ID_CATEGORICALS:
        X[col] = X[col].astype("string")

    categorical_cols = [c for c in X.columns if c not in NUMERIC]
    for col in categorical_cols:
        X[col] = X[col].astype("category")
    for col in NUMERIC:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    return X, y, categorical_cols


def get_splits(X, y, test_size: float = 0.2, val_size: float = 0.2):
    """Stratified train / val / test split (default 60/20/20)."""
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=SEED
    )
    # val_size is a fraction of the *original* data.
    rel_val = val_size / (1.0 - test_size)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_tmp, y_tmp, test_size=rel_val, stratify=y_tmp, random_state=SEED
    )
    return X_tr, X_val, X_test, y_tr, y_val, y_test


if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "data/diabetic_data.csv"
    df = load_and_engineer(path)
    X, y, cats = prepare(df)
    print(f"Rows: {len(df):,}  Features: {X.shape[1]}  Categorical: {len(cats)}")
    print(f"Positive rate (readmit <30d): {y.mean():.3f}")
    print(f"diag_1 categories: {sorted(X['diag_1'].dropna().unique())}")
