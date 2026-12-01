"""
Shared modelling utilities used by training, evaluation, serving and
monitoring, so the metric definitions and the calibration / heuristic
logic exist in exactly one place.

Metric justification (Option A - churn, ~26.5% positives)
    * PR-AUC (average precision): threshold-free, focuses on the
      minority class, and unlike ROC-AUC is not flattered by the large
      number of easy negatives.
    * F1 (churn) and F1-macro: operating-point quality at the tuned
      threshold; F1-macro also penalises a model that ignores the
      majority class.
    * Recall @ Precision >= 0.60: the business question. A retention
      offer costs money, so at least ~60% of flagged customers should be
      genuine churners; we ask how many true churners we still catch.
    * Brier score: probability quality (used to justify calibration).
    * Accuracy is reported only to show why it is NOT used (a
      majority-class model already scores ~73%).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)

TARGET_PRECISION = 0.60
RECALL_AT_P_KEY = f"recall_at_precision_{TARGET_PRECISION:.2f}"


# --------------------------------------------------------------------- metrics
def best_f1_threshold(y_true, proba) -> float:
    """Sweep thresholds and return the one maximising churn-class F1."""
    best_t, best_f1 = 0.5, -1.0
    for t in np.arange(0.05, 0.95, 0.01):
        f1 = f1_score(y_true, (proba >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_t, best_f1 = float(t), f1
    return round(best_t, 2)


def recall_at_precision(y_true, proba, min_precision: float = TARGET_PRECISION) -> float:
    precision, recall, _ = precision_recall_curve(y_true, proba)
    mask = precision >= min_precision
    return float(recall[mask].max()) if mask.any() else 0.0


def evaluate_scores(y_true, proba, threshold: float) -> dict:
    """The single metric suite applied identically to every model."""
    y_true = np.asarray(y_true)
    proba = np.asarray(proba, dtype=float)
    preds = (proba >= threshold).astype(int)
    roc = float(roc_auc_score(y_true, proba)) if len(np.unique(proba)) > 1 else 0.5
    return {
        "threshold": float(threshold),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "roc_auc": roc,
        "f1_churn": float(f1_score(y_true, preds, zero_division=0)),
        "f1_macro": float(f1_score(y_true, preds, average="macro", zero_division=0)),
        RECALL_AT_P_KEY: recall_at_precision(y_true, proba),
        "brier": float(brier_score_loss(y_true, np.clip(proba, 0, 1))),
        "accuracy": float(accuracy_score(y_true, preds)),
    }


# ---------------------------------------------------------------- calibration
def _logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def fit_platt(raw_scores, y_true) -> LogisticRegression:
    """Platt scaling: a 1-D logistic regression on the logit of the raw
    XGBoost score. `scale_pos_weight` inflates raw probabilities; this
    maps them back to real churn frequencies. Monotonic, so ranking
    metrics (PR-AUC, ROC-AUC) are unchanged."""
    return LogisticRegression(C=1e6, max_iter=1000).fit(_logit(raw_scores), y_true)


def apply_platt(calibrator: LogisticRegression, raw_scores) -> np.ndarray:
    return calibrator.predict_proba(_logit(raw_scores))[:, 1]


# ------------------------------------------------------- heuristic baseline
HEURISTIC_GROUPS = ("month_to_month_short_tenure", "month_to_month_long_tenure", "contracted")


def heuristic_groups(df: pd.DataFrame) -> pd.Series:
    """Interpretable business rule: new month-to-month customers churn most.

    * month-to-month contract AND tenure <= 12 months -> highest risk
    * month-to-month contract, tenure > 12 months     -> medium risk
    * one/two-year contract                           -> lowest risk
    """
    mtm = df["Contract"].astype(str).eq("Month-to-month")
    short = pd.to_numeric(df["tenure"], errors="coerce").fillna(0) <= 12
    groups = np.where(mtm & short, HEURISTIC_GROUPS[0],
                      np.where(mtm, HEURISTIC_GROUPS[1], HEURISTIC_GROUPS[2]))
    return pd.Series(groups, index=df.index)


def fit_heuristic_rates(df: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    """Churn rate of each rule group, measured on the TRAINING split only."""
    g = heuristic_groups(df)
    base = float(y.mean())
    return {name: float(y[g == name].mean()) if (g == name).any() else base
            for name in HEURISTIC_GROUPS}


def heuristic_scores(df: pd.DataFrame, rates: dict[str, float]) -> np.ndarray:
    return heuristic_groups(df).map(rates).to_numpy(dtype=float)
