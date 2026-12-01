"""
Phase 1 - Problem formulation, ingestion & leak-free splitting
================================================================

Business objective
    Predict whether a telecom subscriber will cancel before the next
    billing cycle, so the retention team can target offers.

Input feature space
    19 customer attributes (3 numeric, 16 categorical) from the IBM
    Telco Customer Churn dataset. `customerID` is an identifier and is
    never used as a feature. Target: `Churn` (Yes -> 1, No -> 0).

Serving paradigm
    Batch-first (nightly scoring of the whole base, `predict_batch.py`)
    plus an online path (`/predict`) for ad-hoc lookups. Both share one
    inference module so there is no train/serve skew.

Partitioning strategy
    The dataset is cross-sectional (one row per customer, no timestamp),
    so there is no time axis to cut on. We therefore use a STRATIFIED
    70/15/15 train/validation/test split, which keeps the ~26.5% churn
    rate identical in every partition. Validation is used for model
    selection and threshold tuning; test is touched exactly once by
    `evaluate.py`.

Leakage safeguards
    * `split_frames()` splits BEFORE any statistic is computed.
    * Every imputer / scaler / encoder is fitted on the training
      partition only (see `train.py`) and merely applied elsewhere.
    * `customerID` is excluded from features; the target is never part
      of X.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_CSV = DATA_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
SAMPLE_UNSEEN_CSV = DATA_DIR / "sample_unseen_customers.csv"
DATA_URL = (
    "https://raw.githubusercontent.com/AlaaNabil98/"
    "CodeClause_Customer_Churn_Rate_Analysis/main/WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

ID_COL = "customerID"
TARGET = "Churn"
RANDOM_STATE = 42
SPLIT_FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def ensure_raw_data() -> Path:
    """Return the path to the raw CSV, downloading it if it is missing."""
    if not RAW_CSV.exists():
        DATA_DIR.mkdir(exist_ok=True)
        urllib.request.urlretrieve(DATA_URL, RAW_CSV)
    return RAW_CSV


def load_raw() -> pd.DataFrame:
    return pd.read_csv(ensure_raw_data())


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Row-wise, statistic-free cleaning (safe to run before splitting).

    * strips whitespace in text columns
    * `TotalCharges` is blank for customers with tenure 0 -> numeric,
      and set to 0.0 (they have not been billed yet)
    * `SeniorCitizen` 0/1 becomes the strings "0"/"1" (it is a
      categorical flag, not a quantity)
    * `Churn` Yes/No -> 1/0
    * duplicate customer IDs are dropped
    """
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == object or str(out[col].dtype) in ("str", "string"):
            out[col] = out[col].astype(str).str.strip()
    out["TotalCharges"] = pd.to_numeric(out["TotalCharges"], errors="coerce")
    out.loc[(out["tenure"] == 0) & out["TotalCharges"].isna(), "TotalCharges"] = 0.0
    out["SeniorCitizen"] = out["SeniorCitizen"].astype(int).astype(str)
    if TARGET in out.columns:
        out[TARGET] = out[TARGET].map({"Yes": 1, "No": 0}).astype(int)
    out = out.drop_duplicates(subset=ID_COL).reset_index(drop=True)
    return out


def split_frames(df: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """Stratified 70/15/15 split. Returns cleaned frames (with ID + target)."""
    data = clean(load_raw() if df is None else df)
    train, temp = train_test_split(
        data, test_size=1 - SPLIT_FRACTIONS["train"],
        stratify=data[TARGET], random_state=RANDOM_STATE,
    )
    val, test = train_test_split(
        temp, test_size=SPLIT_FRACTIONS["test"] / (SPLIT_FRACTIONS["val"] + SPLIT_FRACTIONS["test"]),
        stratify=temp[TARGET], random_state=RANDOM_STATE,
    )
    return {
        "train": train.reset_index(drop=True),
        "val": val.reset_index(drop=True),
        "test": test.reset_index(drop=True),
    }


def get_splits() -> dict[str, tuple[pd.DataFrame, pd.Series]]:
    """Return {'train'|'val'|'test': (X, y)} with identifiers removed."""
    return {name: (f[FEATURES], f[TARGET]) for name, f in split_frames().items()}


def write_sample_unseen(n: int = 200) -> Path:
    """Write a label-free batch-scoring sample drawn from the TEST split
    (rows the model has never been fitted or tuned on)."""
    test = split_frames()["test"]
    sample = test.sample(n=min(n, len(test)), random_state=RANDOM_STATE)
    sample = sample[[ID_COL] + FEATURES].sort_values(ID_COL)
    sample["SeniorCitizen"] = sample["SeniorCitizen"].astype(int)  # raw-file style
    sample.to_csv(SAMPLE_UNSEEN_CSV, index=False)
    return SAMPLE_UNSEEN_CSV


if __name__ == "__main__":
    for name, frame in split_frames().items():
        print(f"{name:5s} rows={len(frame):5d} churn_rate={frame[TARGET].mean():.4f}")
