"""
Phase 4 - Robustness & edge-case evaluation
=============================================

Fires a suite of dirty / malformed / adversarial payloads at the API
(in-process via FastAPI's TestClient) and records exactly how the
system responds, plus a simulated model outage to demonstrate the
fallback path.

Writes reports/robustness_report.json.
Run from the repository root:   python src/serving/robustness_check.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent))
import app as app_module  # noqa: E402
from data_pipeline import PROJECT_ROOT  # noqa: E402

BASE = {
    "customerID": "EDGE-0000", "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes",
    "Dependents": "No", "tenure": 12, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes", "StreamingMovies": "Yes",
    "Contract": "Month-to-month", "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
    "MonthlyCharges": 95.5, "TotalCharges": 1146.0,
}


def variant(**changes):
    p = dict(BASE)
    p.update(changes)
    return p


def without(key):
    p = dict(BASE)
    p.pop(key)
    return p


CASES = [
    ("valid_baseline", "valid payload", BASE, 200),
    ("senior_as_string", "SeniorCitizen sent as '1'", variant(SeniorCitizen="1"), 200),
    ("missing_total_charges", "TotalCharges omitted -> imputed", without("TotalCharges"), 200),
    ("null_total_charges", "TotalCharges null -> imputed", variant(TotalCharges=None), 200),
    ("blank_category", "Contract is empty string -> mode-imputed", variant(Contract=""), 200),
    ("unseen_category", "PaymentMethod='Crypto wallet' never seen in training", variant(PaymentMethod="Crypto wallet"), 200),
    ("extreme_tenure", "tenure=1000 months (train max ~72) -> clipped", variant(tenure=1000), 200),
    ("extreme_charges", "MonthlyCharges=99999 -> clipped", variant(MonthlyCharges=99999, TotalCharges=99999), 200),
    ("zero_tenure_new_customer", "tenure 0, charges 0", variant(tenure=0, TotalCharges=0.0, MonthlyCharges=0.0), 200),
    ("negative_tenure", "tenure=-5", variant(tenure=-5), 422),
    ("wrong_type", "tenure='abc'", variant(tenure="abc"), 422),
    ("senior_invalid", "SeniorCitizen=7", variant(SeniorCitizen=7), 422),
    ("missing_required_field", "Contract missing", without("Contract"), 422),
    ("unknown_extra_field", "extra field 'foo'", variant(foo="bar"), 422),
    ("null_required_category", "gender=null", variant(gender=None), 422),
    ("infinite_value", "MonthlyCharges=Infinity", None, 422),
    ("empty_object", "{}", {}, 422),
]


def main() -> None:
    client = TestClient(app_module.app, raise_server_exceptions=False)
    rows = []
    for name, description, payload, expected in CASES:
        if name == "infinite_value":  # JSON has no Infinity; send the raw token Python's json emits
            resp = client.post("/predict", content=json.dumps(variant(MonthlyCharges=float("inf"))),
                               headers={"Content-Type": "application/json"})
        else:
            resp = client.post("/predict", json=payload)
        body = resp.json()
        rows.append({
            "case": name, "description": description,
            "expected_status": expected, "actual_status": resp.status_code,
            "as_expected": resp.status_code == expected,
            "churn_probability": body.get("churn_probability"),
            "fallback_used": body.get("fallback_used"),
            "warnings": body.get("warnings"),
            "error": None if resp.status_code == 200 else str(body.get("detail", body))[:140],
        })

    # ---- Simulated outage: model artifacts unavailable ---------------------
    real = (app_module.scorer.preprocessor, app_module.scorer.model, app_module.scorer.calibrator)
    app_module.scorer.preprocessor = app_module.scorer.model = app_module.scorer.calibrator = None
    outage = client.post("/predict", json=BASE)
    health = client.get("/health")
    app_module.scorer.preprocessor, app_module.scorer.model, app_module.scorer.calibrator = real

    # ---- Simulated inference-time failure ------------------------------------
    original = app_module.scorer.model.predict_proba

    def boom(*_a, **_k):
        raise RuntimeError("simulated scoring failure")

    app_module.scorer.model.predict_proba = boom
    runtime_fail = client.post("/predict", json=BASE)
    app_module.scorer.model.predict_proba = original

    report = {
        "cases": rows,
        "all_as_expected": all(r["as_expected"] for r in rows),
        "simulated_outage_model_not_loaded": {
            "predict_status": outage.status_code, "predict_body": outage.json(),
            "health_status": health.status_code, "health_body": health.json(),
        },
        "simulated_inference_exception": {"predict_status": runtime_fail.status_code,
                                          "predict_body": runtime_fail.json()},
        "metrics_after": client.get("/metrics").json(),
    }
    out = PROJECT_ROOT / "reports" / "robustness_report.json"
    out.write_text(json.dumps(report, indent=2))
    for r in rows:
        mark = "OK " if r["as_expected"] else "BAD"
        print(f"[{mark}] {r['case']:<26} status={r['actual_status']} prob={r['churn_probability']} warn={r['warnings']}")
    print("outage ->", outage.status_code, outage.json()["fallback_used"], "| health ->", health.status_code)
    print("runtime failure ->", runtime_fail.status_code, runtime_fail.json()["fallback_used"])
    print("all as expected:", report["all_as_expected"])


if __name__ == "__main__":
    main()
