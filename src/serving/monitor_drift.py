"""
Phase 4 - Drift monitoring
============================

Compares a CURRENT batch of customers against the training-time reference
(artifacts/reference_train.csv.gz) and reports, per feature and for the
model's output score:

    * PSI  (Population Stability Index)  - primary signal
    * KS   (two-sample Kolmogorov-Smirnov statistic + p-value) - numeric features

Alert policy (also documented in the report)
    PSI <  0.10                      -> stable
    0.10 <= PSI < 0.25               -> warn   (investigate, no action)
    PSI >= 0.25                      -> alert  (feature or score drifted materially)
    KS stat >= 0.10 AND p < 0.01     -> raises a numeric feature to at least "warn"
    Overall status = worst feature status. Retraining is triggered when
    (a) the score PSI is an alert, or (b) >= 3 features alert, or (c) any
    alert persists in 2 consecutive monitoring windows. Labels arrive late
    in churn, so input/score drift is the early-warning signal and
    realised PR-AUC on matured labels is the confirmation.

Usage (repository root)
    python src/serving/monitor_drift.py                      # demo: test split + synthetic shift
    python src/serving/monitor_drift.py --current new.csv    # monitor a real batch

Writes reports/drift_report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inference import ARTIFACT_DIR, ChurnScorer  # noqa: E402  (also puts src/ on sys.path)
from data_pipeline import (  # noqa: E402
    CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, PROJECT_ROOT, RANDOM_STATE, split_frames,
)

PSI_WARN, PSI_ALERT = 0.10, 0.25
KS_STAT_WARN, KS_P_WARN = 0.10, 0.01
RETRAIN_ALERT_FEATURES = 3
EPS = 1e-4
N_BINS = 10


def _psi_from_props(expected: np.ndarray, actual: np.ndarray) -> float:
    e = np.clip(expected, EPS, None)
    a = np.clip(actual, EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_numeric(ref: np.ndarray, cur: np.ndarray, n_bins: int = N_BINS) -> float:
    """Bins are quantiles of the REFERENCE; out-of-range current values fall in the end bins."""
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    edges = np.unique(np.quantile(ref[~np.isnan(ref)], np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(ref[~np.isnan(ref)], edges)[0] / max((~np.isnan(ref)).sum(), 1)
    a = np.histogram(cur[~np.isnan(cur)], edges)[0] / max((~np.isnan(cur)).sum(), 1)
    return _psi_from_props(e, a)


def psi_categorical(ref: pd.Series, cur: pd.Series) -> float:
    cats = sorted(set(ref.dropna().astype(str)) | set(cur.dropna().astype(str)))
    e = ref.astype(str).value_counts(normalize=True).reindex(cats).fillna(0).to_numpy()
    a = cur.astype(str).value_counts(normalize=True).reindex(cats).fillna(0).to_numpy()
    return _psi_from_props(e, a)


def status_for(psi: float) -> str:
    return "alert" if psi >= PSI_ALERT else "warn" if psi >= PSI_WARN else "stable"


def compare(reference: pd.DataFrame, current: pd.DataFrame, scorer: ChurnScorer) -> dict:
    features = {}
    for col in NUMERIC_FEATURES:
        psi = psi_numeric(reference[col], pd.to_numeric(current[col], errors="coerce"))
        ks = ks_2samp(reference[col].dropna(), pd.to_numeric(current[col], errors="coerce").dropna())
        status = status_for(psi)
        if status == "stable" and ks.statistic >= KS_STAT_WARN and ks.pvalue < KS_P_WARN:
            status = "warn"
        features[col] = {"type": "numeric", "psi": round(psi, 4), "ks_stat": round(float(ks.statistic), 4),
                         "ks_pvalue": float(f"{ks.pvalue:.3g}"), "status": status}
    for col in CATEGORICAL_FEATURES:
        psi = psi_categorical(reference[col], current[col])
        features[col] = {"type": "categorical", "psi": round(psi, 4), "status": status_for(psi)}

    ref_scores, cur_scores = scorer.raw_scores(reference), scorer.raw_scores(current)
    score_psi = psi_numeric(ref_scores, cur_scores)
    score_ks = ks_2samp(ref_scores, cur_scores)
    score = {"psi": round(score_psi, 4), "ks_stat": round(float(score_ks.statistic), 4),
             "mean_reference": round(float(ref_scores.mean()), 4), "mean_current": round(float(cur_scores.mean()), 4),
             "flag_rate_reference": round(float((ref_scores >= scorer.threshold).mean()), 4),
             "flag_rate_current": round(float((cur_scores >= scorer.threshold).mean()), 4),
             "status": status_for(score_psi)}

    statuses = [f["status"] for f in features.values()] + [score["status"]]
    n_alert = sum(s == "alert" for s in statuses[:-1])
    overall = "alert" if "alert" in statuses else "warn" if "warn" in statuses else "stable"
    retrain = score["status"] == "alert" or n_alert >= RETRAIN_ALERT_FEATURES
    return {"overall_status": overall, "retrain_recommended": retrain, "n_rows_current": int(len(current)),
            "n_feature_alerts": n_alert,
            "features": features, "score": score}


def synthetic_shift(df: pd.DataFrame, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """A plausible bad month: newer, month-to-month, fibre, e-check, pricier customers."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    n = len(out)
    out["tenure"] = (out["tenure"] * 0.4).round()
    out["MonthlyCharges"] = (out["MonthlyCharges"] * 1.35).round(2)
    out["TotalCharges"] = (out["tenure"] * out["MonthlyCharges"]).round(2)
    out.loc[rng.random(n) < 0.70, "Contract"] = "Month-to-month"
    out.loc[rng.random(n) < 0.65, "InternetService"] = "Fiber optic"
    out.loc[rng.random(n) < 0.60, "PaymentMethod"] = "Electronic check"
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Feature / score drift monitor")
    ap.add_argument("--current", type=Path, help="CSV of recent customers (default: demo mode)")
    ap.add_argument("--output", type=Path, default=PROJECT_ROOT / "reports" / "drift_report.json")
    ap.add_argument("--fail-on-alert", action="store_true", help="exit 1 if overall status is alert")
    args = ap.parse_args(argv)

    scorer = ChurnScorer()
    reference = pd.read_csv(ARTIFACT_DIR / "reference_train.csv.gz")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    if args.current:
        scenarios = {"current_batch": pd.read_csv(args.current)[FEATURES]}
    else:
        test = split_frames()["test"][FEATURES]
        scenarios = {"heldout_test_vs_train (expected: stable)": test,
                     "synthetic_shift_vs_train (expected: alert)": synthetic_shift(test)}

    report = {"policy": {"psi_warn": PSI_WARN, "psi_alert": PSI_ALERT,
                         "ks_stat_warn": KS_STAT_WARN, "ks_p_warn": KS_P_WARN,
                         "retrain_if": f"score PSI alert OR >= {RETRAIN_ALERT_FEATURES} feature alerts "
                                       "OR an alert in 2 consecutive windows"},
              "scenarios": {name: compare(reference, df, scorer) for name, df in scenarios.items()}}
    args.output.write_text(json.dumps(report, indent=2))

    worst = "stable"
    for name, res in report["scenarios"].items():
        flagged = {k: v["psi"] for k, v in res["features"].items() if v["status"] != "stable"}
        print(f"{name}: overall={res['overall_status']} score_psi={res['score']['psi']} "
              f"retrain={res['retrain_recommended']} flagged={flagged}")
        if res["overall_status"] == "alert":
            worst = "alert"
    return 1 if (args.fail_on_alert and worst == "alert") else 0


if __name__ == "__main__":
    sys.exit(main())
