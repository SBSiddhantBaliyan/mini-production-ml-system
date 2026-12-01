"""
Phase 2 / 4 - Held-out test evaluation
========================================

Loads the serialized artifacts and scores the untouched TEST split once.
Thresholds come from the validation split (stored in model_meta.json);
nothing is tuned on test.

Writes to reports/:
    test_metrics.json, confusion_matrix.png, pr_curve.png,
    calibration_curve.png, feature_importance.png

Run from the repository root:   python src/evaluate.py
"""

from __future__ import annotations

import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay, average_precision_score, confusion_matrix, precision_recall_curve,
)

from data_pipeline import FEATURES, PROJECT_ROOT, TARGET, split_frames  # noqa: E402
from model_utils import apply_platt, evaluate_scores, heuristic_scores  # noqa: E402

ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
REPORT_DIR = PROJECT_ROOT / "reports"
N_BOOT = 300


def bootstrap_ci(y, p, metric, n=N_BOOT, seed=42):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        vals.append(metric(y[idx], p[idx]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main():
    REPORT_DIR.mkdir(exist_ok=True)
    meta = json.loads((ARTIFACT_DIR / "model_meta.json").read_text())
    pre = joblib.load(ARTIFACT_DIR / "preprocessor.joblib")
    xgb = joblib.load(ARTIFACT_DIR / "model.joblib")
    cal = joblib.load(ARTIFACT_DIR / "calibrator.joblib")
    logreg = joblib.load(ARTIFACT_DIR / "baseline_logreg.joblib")

    test = split_frames()["test"]
    X, y = test[FEATURES], test[TARGET].to_numpy()
    Xt = pre.transform(X)

    raw = xgb.predict_proba(Xt)[:, 1]
    p_xgb = apply_platt(cal, raw)
    p_lr = logreg.predict_proba(Xt)[:, 1]
    p_rule = heuristic_scores(X, meta["heuristic_rates"])
    p_dummy = np.full(len(y), meta["training_churn_rate"])  # constant prior => majority-class behaviour

    thr = meta["decision_threshold"]
    metrics = {
        "n_test": int(len(y)), "churn_rate_test": float(y.mean()),
        "baseline_dummy": evaluate_scores(y, np.zeros(len(y)), 0.5),
        "baseline_rule": evaluate_scores(y, p_rule, meta["baseline_rule_threshold"]),
        "baseline_logreg": evaluate_scores(y, p_lr, meta["baseline_logreg_threshold"]),
        "xgboost_uncalibrated": evaluate_scores(y, raw, 0.5),
        "xgboost_primary": evaluate_scores(y, p_xgb, thr),
    }
    metrics["xgboost_primary"]["pr_auc_95ci"] = bootstrap_ci(y, p_xgb, average_precision_score)
    metrics["baseline_logreg"]["pr_auc_95ci"] = bootstrap_ci(y, p_lr, average_precision_score)
    metrics["xgboost_uncalibrated"]["note"] = "threshold 0.5 on raw scale_pos_weight scores (not tuned)"

    preds = (p_xgb >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, preds).ravel()
    metrics["xgboost_primary"]["confusion"] = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    (REPORT_DIR / "test_metrics.json").write_text(json.dumps(metrics, indent=2))

    # ---- Confusion matrix --------------------------------------------------
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ConfusionMatrixDisplay(confusion_matrix(y, preds), display_labels=["No churn", "Churn"]).plot(
        ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"XGBoost @ threshold {thr:.2f} (test)")
    fig.tight_layout(); fig.savefig(REPORT_DIR / "confusion_matrix.png", dpi=160); plt.close(fig)

    # ---- PR curves ------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    for name, p in [("XGBoost", p_xgb), ("Logistic Reg.", p_lr), ("Rule baseline", p_rule)]:
        pr, rc, _ = precision_recall_curve(y, p)
        ax.plot(rc, pr, label=f"{name} (AP={average_precision_score(y, p):.3f})")
    ax.axhline(y.mean(), color="grey", ls="--", label=f"Dummy (AP={y.mean():.3f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title("Precision-Recall (test)")
    ax.legend(loc="upper right", fontsize=8); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(REPORT_DIR / "pr_curve.png", dpi=160); plt.close(fig)

    # ---- Calibration -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    for name, p in [("Raw (scale_pos_weight)", raw), ("Platt-calibrated", p_xgb)]:
        frac, mean = calibration_curve(y, p, n_bins=8, strategy="quantile")
        ax.plot(mean, frac, marker="o", label=name)
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect")
    ax.set_xlabel("Predicted probability"); ax.set_ylabel("Observed churn rate")
    ax.set_title("Calibration (test)"); ax.legend(fontsize=8); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(REPORT_DIR / "calibration_curve.png", dpi=160); plt.close(fig)

    # ---- Feature importance ----------------------------------------------------------
    names = [n.split("__", 1)[1] for n in pre.get_feature_names_out()]
    imp = xgb.get_booster().get_score(importance_type="gain")
    gains = np.array([imp.get(f"f{i}", 0.0) for i in range(len(names))])
    top = np.argsort(gains)[-15:]
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    ax.barh([names[i] for i in top], gains[top], color="#2a6f97")
    ax.set_xlabel("Average gain"); ax.set_title("Top 15 features (XGBoost)")
    fig.tight_layout(); fig.savefig(REPORT_DIR / "feature_importance.png", dpi=160); plt.close(fig)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
