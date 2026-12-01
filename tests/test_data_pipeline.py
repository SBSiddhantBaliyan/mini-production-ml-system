"""Phase 1 / 2 tests: split integrity, leakage safeguards, cleaning, metrics."""
import numpy as np
import pandas as pd
import pytest

import data_pipeline as dp
import model_utils as mu
import train


@pytest.fixture(scope="module")
def frames():
    return dp.split_frames()


def test_split_sizes_and_disjointness(frames):
    total = sum(len(f) for f in frames.values())
    assert total == len(dp.clean(dp.load_raw()))
    ids = [set(f[dp.ID_COL]) for f in frames.values()]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    assert abs(len(frames["train"]) / total - 0.70) < 0.01


def test_split_is_stratified(frames):
    rates = [f[dp.TARGET].mean() for f in frames.values()]
    assert max(rates) - min(rates) < 0.01


def test_split_is_deterministic(frames):
    again = dp.split_frames()
    assert again["test"][dp.ID_COL].tolist() == frames["test"][dp.ID_COL].tolist()


def test_features_exclude_id_and_target(frames):
    X, y = dp.get_splits()["train"]
    assert dp.ID_COL not in X.columns and dp.TARGET not in X.columns
    assert list(X.columns) == dp.FEATURES and len(X) == len(y)


def test_clean_handles_blank_total_charges():
    raw = dp.load_raw()
    cleaned = dp.clean(raw)
    assert cleaned["TotalCharges"].notna().all()
    assert (cleaned.loc[cleaned["tenure"] == 0, "TotalCharges"] == 0).all()
    assert set(cleaned["SeniorCitizen"].unique()) <= {"0", "1"}
    assert set(cleaned[dp.TARGET].unique()) == {0, 1}


def test_preprocessor_is_fitted_on_train_only(frames):
    """Leakage guard: the scaler's mean must equal the TRAIN mean, not the full-data mean."""
    X_tr = frames["train"][dp.FEATURES]
    pre = train.build_preprocessor().fit(X_tr)
    scaler_mean = pre.named_transformers_["num"].named_steps["scale"].mean_
    np.testing.assert_allclose(scaler_mean, X_tr[dp.NUMERIC_FEATURES].mean().to_numpy(), rtol=1e-9)
    all_mean = pd.concat(frames.values())[dp.NUMERIC_FEATURES].mean().to_numpy()
    assert not np.allclose(scaler_mean, all_mean, rtol=1e-12)


def test_transform_does_not_refit(frames):
    X_tr, X_te = frames["train"][dp.FEATURES], frames["test"][dp.FEATURES]
    pre = train.build_preprocessor().fit(X_tr)
    before = pre.named_transformers_["num"].named_steps["scale"].mean_.copy()
    pre.transform(X_te)
    np.testing.assert_array_equal(before, pre.named_transformers_["num"].named_steps["scale"].mean_)


def test_metrics_perfect_and_dummy():
    y = np.array([0, 0, 0, 1, 1])
    perfect = mu.evaluate_scores(y, y.astype(float), 0.5)
    assert perfect["pr_auc"] == 1.0 and perfect["f1_churn"] == 1.0 and perfect[mu.RECALL_AT_P_KEY] == 1.0
    dummy = mu.evaluate_scores(y, np.zeros(5), 0.5)
    assert dummy["f1_churn"] == 0.0 and dummy[mu.RECALL_AT_P_KEY] == 0.0


def test_heuristic_groups_and_platt_monotonic(frames):
    X, y = frames["train"][dp.FEATURES], frames["train"][dp.TARGET]
    rates = mu.fit_heuristic_rates(X, y)
    assert rates["month_to_month_short_tenure"] > rates["month_to_month_long_tenure"] > rates["contracted"]
    cal = mu.fit_platt(np.linspace(0.01, 0.99, 200), (np.linspace(0, 1, 200) > 0.6).astype(int))
    out = mu.apply_platt(cal, np.linspace(0.01, 0.99, 50))
    assert np.all(np.diff(out) >= 0)
