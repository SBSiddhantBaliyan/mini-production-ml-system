# Mini Production ML System — Telecom Customer Churn (Option A)

BITS Pilani Digital · ML Model Engineering · Graded Assignment 1
**Student:** Siddhant Baliyan (2025EM1100164)
**Repository:** https://github.com/SBSiddhantBaliyan/mini-production-ml-system

An end-to-end, production-style ML system: leak-free preprocessing → baselines and a class-weighted
XGBoost model → calibrated probabilities → a FastAPI online service **and** a batch CLI sharing one
inference module → latency/throughput profiling → robustness checks → drift monitoring.

**Business problem.** Predict whether a subscriber will cancel before the next billing cycle so the
retention team can target offers. Data: [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
(7,043 customers, 19 features, 26.5% churn). The CSV is committed under `data/` (and re-downloaded
automatically by `data_pipeline.py` if missing).

## Results at a glance (held-out test set, n = 1,057)

Thresholds were tuned on the validation split only; the test split is scored once.

| Model | PR-AUC | ROC-AUC | F1 (churn) | F1-macro | Recall @ Precision ≥ 0.60 | Brier |
|---|---|---|---|---|---|---|
| Dummy (majority class) | 0.266 | 0.500 | 0.000 | 0.423 | 0.000 | 0.266 |
| Rule baseline (contract + tenure) | 0.446 | 0.751 | 0.570 | 0.639 | 0.000 | 0.162 |
| Logistic Regression (class-weighted) | 0.659 | 0.845 | 0.626 | 0.726 | 0.658 | 0.163 |
| **XGBoost + Platt calibration** | **0.668** | 0.841 | 0.627 | **0.736** | 0.641 | **0.137** |

Honest reading: XGBoost's PR-AUC edge over logistic regression is **within the bootstrap noise**
(95% CIs 0.615–0.716 vs 0.606–0.711). XGBoost's clear advantages are **probability quality**
(Brier 0.137 vs 0.163, after calibration) and F1-macro. The accuracy of the majority-class dummy
(73.4%) is why accuracy is not used as the headline metric.

Serving performance (single uvicorn worker on a shared 1-CPU sandbox, localhost, 1,000 sequential
requests after warm-up): **p50 17.5 ms · p95 22.9 ms · p99 26.8 ms**;
~53 requests/s with 8 concurrent clients; batch scoring ≈ **94k records/s**
in-process (≈ 29k records/s end-to-end through the CLI, including CSV I/O and start-up).
Latency varies roughly ±30% between runs on a shared machine (an earlier run measured p95 17.5 ms), so re-run
`benchmark.py` on your own hardware. Full tables: `reports/latency_benchmark.json` and the PDF report.

## Repository structure

```
mini-production-ml-system/
├── README.md
├── requirements.txt              # pinned dependencies
├── Dockerfile                    # optional containerised API (not required by the assignment)
├── data/
│   ├── WA_Fn-UseC_-Telco-Customer-Churn.csv
│   └── sample_unseen_customers.csv      # 200 label-free rows from the TEST split, for batch demos
├── artifacts/                    # produced by src/train.py
│   ├── preprocessor.joblib       # fitted ColumnTransformer (train-only fit)
│   ├── model.joblib              # XGBoost
│   ├── calibrator.joblib         # Platt scaling
│   ├── baseline_logreg.joblib
│   ├── model_meta.json           # threshold, ranges, categories, versions, dataset hash
│   ├── training_results.json     # validation metrics of every model
│   └── reference_train.csv.gz    # training features, the drift-monitor reference
├── src/
│   ├── data_pipeline.py          # Phase 1: ingestion, cleaning, stratified leak-free split
│   ├── model_utils.py            # metrics, threshold tuning, calibration, rule baseline
│   ├── train.py                  # Phase 2: baselines, XGBoost tuning, calibration, export
│   ├── evaluate.py               # Phase 2/4: test metrics + plots
│   └── serving/
│       ├── inference.py          # shared scoring engine (API + batch)
│       ├── schemas.py            # Pydantic request/response models
│       ├── app.py                # Phase 3: FastAPI (/health, /predict, /metrics)
│       ├── predict_batch.py      # Phase 3: batch CLI
│       ├── benchmark.py          # Phase 4: latency / throughput profiling
│       ├── robustness_check.py   # Phase 4: edge-case + failure-injection suite
│       └── monitor_drift.py      # Phase 4: PSI / KS drift monitor
├── tests/                        # 38 tests: pipeline, leakage, API, fallback, batch, drift
└── reports/                      # metrics JSONs, figures, the PDF report
```

## Quickstart

All commands run from the repository root (Python 3.12 recommended; pins were verified on 3.12.3).

```bash
python3 -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 1. Train (≈ 5 s)
```bash
python src/train.py
```
Splits, fits the preprocessing pipeline on train only, trains the dummy / rule / logistic baselines and
XGBoost (small grid + early stopping), calibrates, tunes the threshold on validation, and writes `artifacts/`.

### 2. Evaluate on the held-out test set
```bash
python src/evaluate.py
```
Writes `reports/test_metrics.json`, `confusion_matrix.png`, `pr_curve.png`, `calibration_curve.png`,
`feature_importance.png`.

### 3. Online API
```bash
uvicorn app:app --app-dir src/serving --host 0.0.0.0 --port 8000
```
```bash
curl http://localhost:8000/health

curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "customerID": "DEMO-1", "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
  "tenure": 1, "PhoneService": "No", "MultipleLines": "No phone service", "InternetService": "DSL",
  "OnlineSecurity": "No", "OnlineBackup": "Yes", "DeviceProtection": "No", "TechSupport": "No",
  "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check", "MonthlyCharges": 29.85, "TotalCharges": 29.85 }'

curl http://localhost:8000/metrics      # request / fallback / error counters
```
Response: `churn_probability` (calibrated), `churn_prediction`, `decision_threshold`, `model_version`,
`fallback_used`, and `warnings` (e.g. `unseen_category:PaymentMethod=...`). Interactive docs: `/docs`.

### 4. Batch CLI
```bash
python src/serving/predict_batch.py \
    --input data/sample_unseen_customers.csv \
    --output reports/batch_predictions.csv
```
Streams the input in chunks, scores with vectorised inference, logs progress, and writes one row per
input with the record ID: `customerID, churn_probability, churn_prediction, fallback_used, warnings`.
Exit codes: `0` ok · `2` input missing · `3` required feature columns missing.

### 5. Profiling, robustness, drift
```bash
python src/serving/benchmark.py          # reports/latency_benchmark.json + latency_histogram.png
python src/serving/robustness_check.py   # reports/robustness_report.json (17 cases + 2 failure injections)
python src/serving/monitor_drift.py      # reports/drift_report.json (stable vs. synthetic-shift demo)
python src/serving/monitor_drift.py --current new_batch.csv --fail-on-alert    # real monitoring run
```

### 6. Tests
```bash
python -m pytest tests -v
```
Covers split disjointness/stratification/determinism, **train-only fitting of the preprocessor** (leakage
guard), schema rejection (422), tolerated dirty inputs, both fallback paths, `/metrics` counters,
equivalence of the two input-preparation code paths, batch CLI (chunking, errors, dirty rows) and PSI/drift logic.

### 7. Docker (optional)
```bash
docker build -t churn-api .
docker run -p 8000:8000 churn-api
```
*(The Dockerfile has not been exercised in the author's environment; the venv route above is the verified path.)*

## Design decisions

| Topic | Decision | Why |
|---|---|---|
| Split | Stratified 70/15/15, seed 42 | The data is cross-sectional (no timestamp), so there is no time cut to make; stratification keeps the 26.5% churn rate in every partition. |
| Leakage | Imputers/scaler/encoder are fitted on train only; `customerID` and the target never enter X | Enforced and unit-tested (`test_preprocessor_is_fitted_on_train_only`). |
| Imbalance | `scale_pos_weight` (≈ 2.77) + F1-tuned threshold | Per the handout: weighting/threshold tuning, **no oversampling**. |
| Calibration | Platt scaling on validation scores | `scale_pos_weight` inflates probabilities; calibration drops Brier 0.163 → 0.137 on test without changing ranking metrics. |
| Metrics | PR-AUC, F1, F1-macro, Recall@Precision≥0.60, Brier | Accuracy is misleading at 73% majority; Recall@Precision reflects a retention budget where offers must mostly reach true churners. |
| Serving | Batch-first, online path for ad-hoc lookups; one shared `inference.py` | Zero train/serve skew; identical robustness rules online and offline. |
| Dirty inputs | Missing → imputed; unseen category → all-zero one-hot; out-of-range → clipped; all reported in `warnings` | Degrades gracefully and stays observable. Malformed payloads (wrong type, negative, unknown fields, NaN/Inf) → 422. |
| Reliability | Model failure → heuristic rule score (train-measured churn rates by contract × tenure), else base rate; `fallback_used=true`; `/health` → 503; `/metrics` counts fallbacks | The caller always gets a labelled, usable answer, and ops can alert on the fallback rate. |

## Monitoring blueprint (implemented in `monitor_drift.py`)

| Signal | Metric | Warn | Alert / action |
|---|---|---|---|
| Feature drift | PSI vs. training reference (numeric: reference-quantile bins; categorical: category shares) | ≥ 0.10 | ≥ 0.25 |
| Numeric shape | KS statistic + p-value | stat ≥ 0.10 and p < 0.01 | (raises a numeric feature to ≥ warn) |
| Score drift | PSI of the calibrated score, plus flag rate vs. reference | ≥ 0.10 | ≥ 0.25 |
| System | p50/p95/p99 latency, error rate, **fallback rate** (`/metrics`) | p95 > 100 ms; fallback > 1% | fallback > 5% or any 5xx burst → page |
| Retraining trigger | Score-PSI alert **or** ≥ 3 feature alerts **or** an alert in 2 consecutive windows | — | schedule retrain; confirm with realised PR-AUC once labels mature |

Demo result: held-out test vs. training → **stable** (score PSI 0.006); synthetic "bad month" (newer,
pricier, month-to-month customers) → **alert** (score PSI 0.91; tenure, charges, contract, internet
service, payment method all flagged; retraining recommended).

## Known limitations

* No temporal axis in this dataset, so look-ahead leakage cannot occur by construction — but it also
  means time-based drift is only demonstrated on a *synthetic* shift.
* The test set is small (1,057 rows); model differences below ~0.05 PR-AUC are not statistically distinguishable.
* Serving uses one uvicorn worker (≈ 53 req/s measured on a 1-CPU sandbox). Add workers / replicas for more throughput; benchmark numbers are indicative, not guarantees.
* Thresholds on the alert policy (0.10/0.25 PSI, 1%/5% fallback) are standard rules of thumb, not tuned to a real traffic history.
* Artifacts are joblib pickles: load only artifacts you trained yourself, with the pinned library versions recorded in `model_meta.json`.
