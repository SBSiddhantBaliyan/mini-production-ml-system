"""
Phase 2 - Preprocessing, baselines & model engineering
=======================================================

Pipeline, in order
  1. Leak-free stratified train/val/test split (data_pipeline.py).
  2. ColumnTransformer: median-impute + scale numerics, most-frequent
     impute + one-hot categoricals (unknown categories ignored). FIT ON
     THE TRAINING PARTITION ONLY; validation/test/inference only call
     `.transform()`.
  3. Baselines, all scored with the same metric suite:
       - majority-class dummy                      (the "do nothing" floor)
       - interpretable business rule (contract + tenure)
       - cost-sensitive Logistic Regression
  4. Primary model: XGBoost with `scale_pos_weight` (class-weighted
     loss, no oversampling). A small grid over depth / learning rate is
     scored by validation PR-AUC, with early stopping on validation.
  5. Platt calibration of the XGBoost scores on the validation set
     (scale_pos_weight inflates raw probabilities).
  6. Decision threshold tuned on validation to maximise churn-class F1.
  7. Serialization to artifacts/ (joblib + json). Also writes the
     training-set reference sample used by the drift monitor and the
     label-free batch-scoring sample under data/.

Run from the repository root:   python src/train.py
"""

from __future__ import annotations

import hashlib
import itertools
import json
import platform
import time

import joblib
import numpy as np
import sklearn
import xgboost
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from data_pipeline import (
    CATEGORICAL_FEATURES, FEATURES, ID_COL, NUMERIC_FEATURES, PROJECT_ROOT, RAW_CSV,
    RANDOM_STATE, TARGET, ensure_raw_data, split_frames, write_sample_unseen,
)
from model_utils import (
    HEURISTIC_GROUPS, apply_platt, best_f1_threshold, evaluate_scores,
    fit_heuristic_rates, fit_platt, heuristic_scores,
)

ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
MODEL_VERSION = "xgboost-v1"


def build_preprocessor() -> ColumnTransformer:
    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, NUMERIC_FEATURES),
        ("cat", categorical_pipe, CATEGORICAL_FEATURES),
    ])


def fit_xgboost(X_train_t, y_train, X_val_t, y_val, scale_pos_weight):
    """Small grid scored by validation PR-AUC; early stopping per candidate."""
    best_model, best_score, best_params = None, -1.0, None
    for max_depth, lr in itertools.product([3, 4, 5], [0.03, 0.05]):
        model = XGBClassifier(
            n_estimators=600, max_depth=max_depth, learning_rate=lr,
            subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
            scale_pos_weight=scale_pos_weight, eval_metric="aucpr",
            early_stopping_rounds=30, random_state=RANDOM_STATE, n_jobs=-1,
        )
        model.fit(X_train_t, y_train, eval_set=[(X_val_t, y_val)], verbose=False)
        score = average_precision_score(y_val, model.predict_proba(X_val_t)[:, 1])
        if score > best_score:
            best_model, best_score = model, score
            best_params = {"max_depth": max_depth, "learning_rate": lr,
                           "best_iteration": int(model.best_iteration)}
    return best_model, best_params


def main():
    ARTIFACT_DIR.mkdir(exist_ok=True)
    ensure_raw_data()
    frames = split_frames()
    train, val = frames["train"], frames["val"]
    X_train, y_train = train[FEATURES], train[TARGET]
    X_val, y_val = val[FEATURES], val[TARGET]

    preprocessor = build_preprocessor()
    X_train_t = preprocessor.fit_transform(X_train)   # fit ONLY on train
    X_val_t = preprocessor.transform(X_val)           # transform only
    results: dict = {"split_sizes": {k: len(v) for k, v in frames.items()},
                     "churn_rate": {k: float(v[TARGET].mean()) for k, v in frames.items()}}

    # ---- Baseline 0: majority-class dummy ------------------------------
    dummy = DummyClassifier(strategy="most_frequent").fit(X_train_t, y_train)
    results["baseline_dummy"] = {
        **evaluate_scores(y_val, dummy.predict_proba(X_val_t)[:, 1], 0.5),
        "note": "Predicts 'No churn' for everyone; PR-AUC equals the churn base rate "
                "and accuracy (~73%) is misleading under imbalance.",
    }

    # ---- Baseline 1: interpretable business rule ------------------------
    heuristic_rates = fit_heuristic_rates(X_train, y_train)
    h_val = heuristic_scores(X_val, heuristic_rates)
    h_thr = best_f1_threshold(y_val, h_val)
    results["baseline_rule"] = {**evaluate_scores(y_val, h_val, h_thr),
                                "group_churn_rates_train": heuristic_rates}

    # ---- Baseline 2: cost-sensitive Logistic Regression -----------------
    logreg = LogisticRegression(max_iter=1000, class_weight="balanced").fit(X_train_t, y_train)
    lr_val = logreg.predict_proba(X_val_t)[:, 1]
    lr_thr = best_f1_threshold(y_val, lr_val)
    results["baseline_logreg"] = evaluate_scores(y_val, lr_val, lr_thr)

    # ---- Primary model: class-weighted XGBoost --------------------------
    scale_pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())
    xgb, best_params = fit_xgboost(X_train_t, y_train, X_val_t, y_val, scale_pos_weight)
    raw_val = xgb.predict_proba(X_val_t)[:, 1]

    # ---- Calibration + threshold tuning (validation only) ---------------
    calibrator = fit_platt(raw_val, y_val)
    cal_val = apply_platt(calibrator, raw_val)
    threshold = best_f1_threshold(y_val, cal_val)
    results["xgboost_uncalibrated"] = evaluate_scores(y_val, raw_val, best_f1_threshold(y_val, raw_val))
    results["xgboost_primary"] = {
        **evaluate_scores(y_val, cal_val, threshold),
        "scale_pos_weight": scale_pos_weight, "best_params": best_params,
    }

    # ---- Serialize artifacts ---------------------------------------------
    joblib.dump(preprocessor, ARTIFACT_DIR / "preprocessor.joblib")
    xgb.set_params(n_jobs=1)  # serving is single-row/vectorised; avoid thread overhead
    joblib.dump(xgb, ARTIFACT_DIR / "model.joblib")
    joblib.dump(calibrator, ARTIFACT_DIR / "calibrator.joblib")
    joblib.dump(logreg, ARTIFACT_DIR / "baseline_logreg.joblib")

    meta = {
        "model_version": MODEL_VERSION,
        "model_type": "XGBClassifier + Platt calibration",
        "feature_columns_numeric": NUMERIC_FEATURES,
        "feature_columns_categorical": CATEGORICAL_FEATURES,
        "decision_threshold": threshold,
        "baseline_logreg_threshold": lr_thr,
        "baseline_rule_threshold": h_thr,
        "training_churn_rate": float(y_train.mean()),
        "heuristic_rates": heuristic_rates,
        "heuristic_groups": list(HEURISTIC_GROUPS),
        "scale_pos_weight": scale_pos_weight,
        "best_params": best_params,
        "numeric_ranges": {c: [float(X_train[c].min()), float(X_train[c].max())] for c in NUMERIC_FEATURES},
        "categories": {c: sorted(X_train[c].astype(str).unique().tolist()) for c in CATEGORICAL_FEATURES},
        "trained_at_unix": time.time(),
        "dataset_sha256": hashlib.sha256(RAW_CSV.read_bytes()).hexdigest(),
        "versions": {"python": platform.python_version(), "scikit_learn": sklearn.__version__,
                     "xgboost": xgboost.__version__},
    }
    (ARTIFACT_DIR / "model_meta.json").write_text(json.dumps(meta, indent=2))
    (ARTIFACT_DIR / "training_results.json").write_text(json.dumps(results, indent=2))

    # Reference sample for the drift monitor (training features only, no labels/IDs)
    X_train.to_csv(ARTIFACT_DIR / "reference_train.csv.gz", index=False)
    write_sample_unseen()

    print(json.dumps(results, indent=2))
    print(f"\nArtifacts written to {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
