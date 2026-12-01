"""Phase 3 / 4 tests: API contract, validation, robustness, fallback, batch CLI, drift."""
import copy
import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import app as app_module
import predict_batch
import monitor_drift as md
from data_pipeline import FEATURES, SAMPLE_UNSEEN_CSV
from inference import ChurnScorer


@pytest.fixture()
def client():
    return TestClient(app_module.app, raise_server_exceptions=False)


def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok" and r.json()["model_loaded"] is True


def test_predict_valid(client, valid_payload):
    r = client.post("/predict", json=valid_payload)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["churn_prediction"] in ("Yes", "No") and body["fallback_used"] is False
    assert body["customerID"] == "T-1" and body["warnings"] == []
    assert "X-Response-Time-ms" in r.headers


def test_prediction_matches_threshold(client, valid_payload):
    body = client.post("/predict", json=valid_payload).json()
    expected = "Yes" if body["churn_probability"] >= body["decision_threshold"] else "No"
    assert body["churn_prediction"] == expected


@pytest.mark.parametrize("mutate", [
    lambda p: p.pop("Contract"),                      # missing field
    lambda p: p.update(tenure="abc"),                 # wrong type
    lambda p: p.update(tenure=-1),                    # negative
    lambda p: p.update(MonthlyCharges=-5),            # negative
    lambda p: p.update(SeniorCitizen=5),              # out of domain
    lambda p: p.update(extra_field=1),                # unknown field
    lambda p: p.update(gender=None),                  # null required
])
def test_malformed_payloads_rejected_with_422(client, valid_payload, mutate):
    p = copy.deepcopy(valid_payload)
    mutate(p)
    r = client.post("/predict", json=p)
    assert r.status_code == 422 and r.json()["error"] == "validation_error"


def test_infinity_is_rejected_not_500(client, valid_payload):
    p = dict(valid_payload, MonthlyCharges=float("inf"))
    r = client.post("/predict", content=json.dumps(p), headers={"Content-Type": "application/json"})
    assert r.status_code == 422


def test_empty_body_rejected(client):
    assert client.post("/predict", json={}).status_code == 422


def test_missing_total_charges_is_imputed(client, valid_payload):
    p = {k: v for k, v in valid_payload.items() if k != "TotalCharges"}
    r = client.post("/predict", json=p)
    assert r.status_code == 200 and "missing_or_invalid:TotalCharges" in r.json()["warnings"]


def test_unseen_category_is_tolerated_and_flagged(client, valid_payload):
    r = client.post("/predict", json=dict(valid_payload, PaymentMethod="Crypto wallet"))
    assert r.status_code == 200
    assert any(w.startswith("unseen_category:PaymentMethod") for w in r.json()["warnings"])


def test_extreme_outlier_is_clipped_and_flagged(client, valid_payload):
    r = client.post("/predict", json=dict(valid_payload, tenure=1000))
    assert r.status_code == 200
    assert any(w.startswith("out_of_range:tenure") for w in r.json()["warnings"])


def test_senior_citizen_accepts_int_and_string(client, valid_payload):
    a = client.post("/predict", json=dict(valid_payload, SeniorCitizen=1)).json()["churn_probability"]
    b = client.post("/predict", json=dict(valid_payload, SeniorCitizen="1")).json()["churn_probability"]
    assert a == b


def test_fallback_when_model_not_loaded(client, valid_payload, monkeypatch):
    monkeypatch.setattr(app_module.scorer, "model", None)
    assert client.get("/health").status_code == 503
    r = client.post("/predict", json=valid_payload)
    body = r.json()
    assert r.status_code == 200 and body["fallback_used"] is True
    assert body["model_version"] == "fallback-heuristic"
    assert "fallback_reason:model_not_loaded" in body["warnings"]


def test_fallback_when_inference_raises(client, valid_payload, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("boom")
    monkeypatch.setattr(app_module.scorer.model, "predict_proba", boom)
    r = client.post("/predict", json=valid_payload)
    assert r.status_code == 200 and r.json()["fallback_used"] is True


def test_metrics_counts_fallbacks(client, valid_payload, monkeypatch):
    before = client.get("/metrics").json()
    monkeypatch.setattr(app_module.scorer, "model", None)
    client.post("/predict", json=valid_payload)
    after = client.get("/metrics").json()
    assert after["fallbacks"] == before["fallbacks"] + 1 and after["fallback_rate"] > 0


def test_heuristic_fallback_ranks_risk_sensibly(valid_payload, monkeypatch):
    s = ChurnScorer()
    monkeypatch.setattr(s, "model", None)
    risky = pd.DataFrame([valid_payload])
    safe = pd.DataFrame([dict(valid_payload, Contract="Two year", tenure=60)])
    assert s.score(risky)["churn_probability"][0] > s.score(safe)["churn_probability"][0]


def test_small_and_vectorized_prepare_agree():
    s = ChurnScorer()
    df = pd.read_csv(SAMPLE_UNSEEN_CSV).astype(object).head(60).copy()
    df.loc[0, "TotalCharges"] = None
    df.loc[1, "Contract"] = "Weekly"
    df.loc[2, "tenure"] = 5000
    df.loc[3, "SeniorCitizen"] = "1"
    Xs, ws = s._prepare_small(df)
    Xv, wv = s._prepare_vectorized(df)
    np.testing.assert_allclose(Xs[["tenure", "MonthlyCharges", "TotalCharges"]].to_numpy(float),
                               Xv[["tenure", "MonthlyCharges", "TotalCharges"]].to_numpy(float), equal_nan=True)
    fill = lambda d: d.astype(object).where(d.notna(), "<NA>")  # noqa: E731
    assert fill(Xs.drop(columns=["tenure", "MonthlyCharges", "TotalCharges"])).equals(
        fill(Xv.drop(columns=["tenure", "MonthlyCharges", "TotalCharges"])))
    assert [sorted(a) for a in ws] == [sorted(b) for b in wv]


def test_scoring_is_deterministic_and_batch_consistent(valid_payload):
    s = ChurnScorer()
    df = pd.DataFrame([valid_payload] * 3)
    out = s.score(df)["churn_probability"].to_numpy()
    assert len(set(out)) == 1
    one = s.score(pd.DataFrame([valid_payload]))["churn_probability"][0]
    assert one == out[0]


# ----------------------------------------------------------------- batch CLI
def test_batch_cli_end_to_end(tmp_path):
    out = tmp_path / "preds.csv"
    code = predict_batch.main(["--input", str(SAMPLE_UNSEEN_CSV), "--output", str(out)])
    assert code == 0
    preds, src = pd.read_csv(out), pd.read_csv(SAMPLE_UNSEEN_CSV)
    assert len(preds) == len(src) and preds["customerID"].tolist() == src["customerID"].tolist()
    assert preds["churn_probability"].between(0, 1).all() and not preds["fallback_used"].any()


def test_batch_cli_chunking_gives_same_result(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    predict_batch.main(["--input", str(SAMPLE_UNSEEN_CSV), "--output", str(a)])
    predict_batch.main(["--input", str(SAMPLE_UNSEEN_CSV), "--output", str(b), "--chunk-size", "37"])
    pd.testing.assert_frame_equal(pd.read_csv(a), pd.read_csv(b))


def test_batch_cli_missing_file_and_missing_columns(tmp_path):
    assert predict_batch.main(["--input", str(tmp_path / "nope.csv"), "--output", str(tmp_path / "o.csv")]) == 2
    bad = tmp_path / "bad.csv"
    pd.read_csv(SAMPLE_UNSEEN_CSV).drop(columns=["Contract"]).to_csv(bad, index=False)
    assert predict_batch.main(["--input", str(bad), "--output", str(tmp_path / "o.csv")]) == 3


def test_batch_cli_dirty_rows_are_flagged_not_fatal(tmp_path):
    df = pd.read_csv(SAMPLE_UNSEEN_CSV).astype(object).head(20)
    df.loc[0, "TotalCharges"] = ""
    df.loc[1, "PaymentMethod"] = "Barter"
    src, out = tmp_path / "dirty.csv", tmp_path / "out.csv"
    df.to_csv(src, index=False)
    assert predict_batch.main(["--input", str(src), "--output", str(out)]) == 0
    res = pd.read_csv(out)
    assert len(res) == 20 and res["warnings"].notna().sum() == 2


# -------------------------------------------------------------------- drift
def test_psi_identical_is_zero_and_shift_is_large():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 5000)
    assert md.psi_numeric(a, a.copy()) < 1e-6
    assert md.psi_numeric(a, rng.normal(1.5, 1, 5000)) > md.PSI_ALERT


def test_psi_categorical_detects_new_category():
    ref = pd.Series(["a"] * 80 + ["b"] * 20)
    assert md.psi_categorical(ref, ref) < 1e-6
    assert md.psi_categorical(ref, pd.Series(["a"] * 40 + ["b"] * 20 + ["c"] * 40)) > md.PSI_ALERT


def test_drift_monitor_stable_vs_shifted():
    from data_pipeline import split_frames
    s = ChurnScorer()
    ref = pd.read_csv(md.ARTIFACT_DIR / "reference_train.csv.gz")
    test = split_frames()["test"][FEATURES]
    assert md.compare(ref, test, s)["overall_status"] == "stable"
    shifted = md.compare(ref, md.synthetic_shift(test), s)
    assert shifted["overall_status"] == "alert" and shifted["retrain_recommended"] is True
