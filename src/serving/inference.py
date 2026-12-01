"""
Shared inference engine used by BOTH the online API and the batch CLI.

Keeping one implementation guarantees zero train/serve skew and means
robustness rules (missing values, unseen categories, outliers) behave
identically online and offline.

Behaviour on dirty inputs (every case is reported in `warnings`)
    * missing / unparsable numeric        -> NaN -> median-imputed by the fitted imputer
    * missing / blank categorical         -> NaN -> mode-imputed by the fitted imputer
    * category unseen in training         -> one-hot encoder (handle_unknown="ignore") -> all zeros
    * numeric outside the training range  -> clipped to [train_min, train_max]
    * model/preprocessor unavailable, or inference raises
                                          -> heuristic rule fallback (contract + tenure),
                                             or the training churn base rate if that fails too;
                                             rows are flagged `fallback_used=True`
"""

from __future__ import annotations

import json
import logging
import math
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data_pipeline import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, PROJECT_ROOT  # noqa: E402
from model_utils import apply_platt, heuristic_scores  # noqa: E402

logger = logging.getLogger("churn-inference")

ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
DEFAULT_PRIOR = 0.265
DEFAULT_THRESHOLD = 0.5
SMALL_BATCH = 256  # at or below this, a plain-Python row loop beats per-column pandas calls


class ChurnScorer:
    def __init__(self, artifact_dir: Path = ARTIFACT_DIR):
        self.artifact_dir = Path(artifact_dir)
        self.preprocessor = None
        self.model = None
        self.calibrator = None
        self.meta: dict = {}
        self.load_error: str | None = None
        self._load()

    # ------------------------------------------------------------------ setup
    def _load(self) -> None:
        try:  # meta first: the heuristic fallback only needs this file
            with open(self.artifact_dir / "model_meta.json") as f:
                self.meta = json.load(f)
        except Exception as exc:  # noqa: BLE001
            self.load_error = f"meta: {exc}"
            logger.error("Failed to load model_meta.json: %s", exc)
        try:
            self.preprocessor = joblib.load(self.artifact_dir / "preprocessor.joblib")
            self.model = joblib.load(self.artifact_dir / "model.joblib")
            self.calibrator = joblib.load(self.artifact_dir / "calibrator.joblib")
            try:
                self.model.set_params(n_jobs=1)  # no thread-pool overhead on small batches
            except Exception:  # noqa: BLE001
                pass
            logger.info("Model, calibrator and preprocessor loaded.")
        except Exception as exc:  # noqa: BLE001 - any load failure degrades, never crashes
            self.preprocessor = self.model = self.calibrator = None
            self.load_error = f"artifacts: {exc}"
            logger.error("Failed to load model artifacts: %s", exc)

    @property
    def loaded(self) -> bool:
        return self.preprocessor is not None and self.model is not None and self.calibrator is not None

    @property
    def threshold(self) -> float:
        return float(self.meta.get("decision_threshold", DEFAULT_THRESHOLD))

    @property
    def prior(self) -> float:
        return float(self.meta.get("training_churn_rate", DEFAULT_PRIOR))

    @property
    def model_version(self) -> str:
        return self.meta.get("model_version", "unknown")

    # ------------------------------------------------------------ preparation
    def prepare(self, df: pd.DataFrame) -> tuple[pd.DataFrame, list[list[str]]]:
        """Coerce raw rows to the training schema; return (X, per-row warnings).

        Raises ValueError only for a structural problem (required columns absent).
        Two equivalent implementations: a row loop for small inputs (online
        requests; per-column pandas overhead would dominate) and a vectorised
        one for batch files. tests/test_serving.py asserts they agree.
        """
        missing_cols = [c for c in FEATURES if c not in df.columns]
        if missing_cols:
            raise ValueError(f"missing required columns: {missing_cols}")
        if len(df) <= SMALL_BATCH:
            return self._prepare_small(df)
        return self._prepare_vectorized(df)

    def _prepare_small(self, df: pd.DataFrame) -> tuple[pd.DataFrame, list[list[str]]]:
        ranges = self.meta.get("numeric_ranges", {})
        cats = self.meta.get("categories", {})
        rows, warns = [], []
        for rec in df[FEATURES].to_dict("records"):
            w: list[str] = []
            out: dict = {}
            for col in NUMERIC_FEATURES:
                try:
                    v = float(rec[col])
                except (TypeError, ValueError):
                    v = math.nan
                if not math.isfinite(v):
                    w.append(f"missing_or_invalid:{col}")
                    out[col] = math.nan
                    continue
                if col in ranges:
                    lo, hi = ranges[col]
                    if v < lo or v > hi:
                        w.append(f"out_of_range:{col}={v:g}->clipped")
                        v = min(max(v, lo), hi)
                out[col] = v
            for col in CATEGORICAL_FEATURES:
                v = rec[col]
                if col == "SeniorCitizen":
                    try:
                        f = float(v)
                        s = str(int(f)) if f in (0.0, 1.0) else None
                    except (TypeError, ValueError):
                        s = None
                else:
                    s = None if pd.isna(v) else str(v).strip()
                if s in (None, "", "None"):
                    w.append(f"missing_or_invalid:{col}")
                    out[col] = np.nan
                    continue
                if col in cats and s not in cats[col]:
                    w.append(f"unseen_category:{col}={s}")
                out[col] = s
            rows.append(out)
            warns.append(w)
        X = pd.DataFrame(rows, columns=FEATURES)
        for col in CATEGORICAL_FEATURES:
            X[col] = X[col].astype(object)
        return X, warns

    def _prepare_vectorized(self, df: pd.DataFrame) -> tuple[pd.DataFrame, list[list[str]]]:

        X = df[FEATURES].copy().reset_index(drop=True)
        warns: list[list[str]] = [[] for _ in range(len(X))]
        ranges = self.meta.get("numeric_ranges", {})
        cats = self.meta.get("categories", {})

        def flag(mask, text):
            for i in np.flatnonzero(np.asarray(mask)):
                warns[i].append(text(i) if callable(text) else text)

        for col in NUMERIC_FEATURES:
            s = pd.to_numeric(X[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
            flag(s.isna(), f"missing_or_invalid:{col}")
            if col in ranges:
                lo, hi = ranges[col]
                outside = (s < lo) | (s > hi)
                flag(outside, lambda i, c=col, v=s: f"out_of_range:{c}={v.iloc[i]:g}->clipped")
                s = s.clip(lo, hi)
            X[col] = s.astype(float)

        for col in CATEGORICAL_FEATURES:
            if col == "SeniorCitizen":  # 0 / 1 / "0" / "1" / 0.0 -> "0" | "1"
                num = pd.to_numeric(X[col], errors="coerce")
                s = num.map(lambda v: str(int(v)) if v in (0.0, 1.0) else None).astype(object)
            else:
                raw = X[col].astype(object)
                s = raw.where(raw.isna(), raw.astype(str).str.strip())
            blank = s.isna() | (s == "") | (s == "None")
            s = s.where(~blank, np.nan)
            flag(blank, f"missing_or_invalid:{col}")
            if col in cats:
                unseen = ~blank & ~s.isin(cats[col])
                flag(unseen, lambda i, c=col, v=s: f"unseen_category:{c}={v.iloc[i]}")
            X[col] = s.astype(object)
        return X, warns

    # ---------------------------------------------------------------- scoring
    def _fallback(self, X: pd.DataFrame | None, df_len: int) -> np.ndarray:
        rates = self.meta.get("heuristic_rates")
        if X is not None and rates:
            try:
                return heuristic_scores(X, rates)
            except Exception as exc:  # noqa: BLE001
                logger.error("Heuristic fallback failed: %s", exc)
        return np.full(df_len, self.prior)

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        """Vectorised scoring of a frame of raw rows.

        Returns columns: churn_probability, churn_prediction, fallback_used,
        model_version, warnings (list[str]).
        """
        X, warns = self.prepare(df)  # ValueError (missing columns) propagates to the caller
        n = len(X)
        reason = None
        if self.loaded:
            try:
                raw = self.model.predict_proba(self.preprocessor.transform(X))[:, 1]
                proba = apply_platt(self.calibrator, raw)
            except Exception as exc:  # noqa: BLE001
                logger.error("Inference failed, using fallback: %s", exc)
                proba, reason = self._fallback(X, n), "inference_error"
        else:
            logger.warning("Model not loaded (%s); using fallback", self.load_error)
            proba, reason = self._fallback(X, n), "model_not_loaded"

        fallback = reason is not None
        if fallback:
            for w in warns:
                w.append(f"fallback_reason:{reason}")
        out = pd.DataFrame({
            "churn_probability": np.round(proba, 4),
            "churn_prediction": np.where(proba >= self.threshold, "Yes", "No"),
            "fallback_used": fallback,
            "model_version": "fallback-heuristic" if fallback else self.model_version,
            "warnings": warns,
        })
        return out

    def raw_scores(self, df: pd.DataFrame) -> np.ndarray:
        """Calibrated probabilities only (used by the drift monitor)."""
        return self.score(df)["churn_probability"].to_numpy()
