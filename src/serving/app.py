"""
Phase 3 - Online inference path (FastAPI)
============================================

Endpoints
    GET  /health   liveness/readiness: 200 if the model is loaded, 503 if degraded
    GET  /metrics  operational counters (requests, fallbacks, errors, fallback rate)
    POST /predict  single-customer churn probability + decision

Design notes
    * Scoring logic lives in `inference.py` and is shared with the batch CLI.
    * Pydantic (`schemas.py`) rejects malformed payloads with a 422 before
      they reach the model; tolerated-but-unusual inputs (missing
      TotalCharges, unseen category, out-of-range numeric) are scored and
      reported in the response `warnings`.
    * Fallback & reliability: if artifacts fail to load, or inference
      raises, the service answers with a heuristic rule score (or the
      training base rate) and `fallback_used=true` instead of a bare 500.
      Every fallback is counted on /metrics so a rising rate can alert.
    * Every request is logged with its latency; the middleware also
      returns it in the `X-Response-Time-ms` header.

Run from the repository root:
    uvicorn app:app --app-dir src/serving --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import logging
import threading
import time

import pandas as pd
from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from inference import ChurnScorer
from schemas import CustomerFeatures, HealthResponse, PredictionResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("churn-api")

app = FastAPI(
    title="Customer Churn Prediction API",
    description="Online scoring service for telecom customer churn risk.",
    version="1.0.0",
)

# Load artifacts once at process start, not per request.
scorer = ChurnScorer()

_counters = {"predict_requests": 0, "fallbacks": 0, "unhandled_errors": 0}
_lock = threading.Lock()


def _bump(name: str) -> None:
    with _lock:
        _counters[name] += 1


@app.middleware("http")
async def log_latency(request: Request, call_next):
    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        logger.error("%s %s -> exception (%.2f ms)", request.method, request.url.path,
                     (time.perf_counter() - start) * 1000)
        raise
    elapsed_ms = (time.perf_counter() - start) * 1000
    logger.info("%s %s -> %d (%.2f ms)", request.method, request.url.path, response.status_code, elapsed_ms)
    response.headers["X-Response-Time-ms"] = f"{elapsed_ms:.2f}"
    return response


@app.get("/health", response_model=HealthResponse)
def health(response: Response):
    if not scorer.loaded:
        response.status_code = 503  # tells load balancers / orchestrators "not ready"
    return HealthResponse(
        status="ok" if scorer.loaded else "degraded",
        model_loaded=scorer.loaded,
        model_version=scorer.model_version if scorer.loaded else None,
    )


@app.get("/metrics")
def metrics():
    with _lock:
        snap = dict(_counters)
    total = snap["predict_requests"]
    snap["fallback_rate"] = round(snap["fallbacks"] / total, 4) if total else 0.0
    return snap


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerFeatures):
    _bump("predict_requests")
    row = pd.DataFrame([customer.model_dump()])
    result = scorer.score(row).iloc[0]
    if result["fallback_used"]:
        _bump("fallbacks")
    return PredictionResponse(
        customerID=customer.customerID,
        churn_probability=float(result["churn_probability"]),
        churn_prediction=result["churn_prediction"],
        decision_threshold=scorer.threshold,
        model_version=result["model_version"],
        fallback_used=bool(result["fallback_used"]),
        warnings=list(result["warnings"]),
    )


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    # Return only location + message per error. The default handler echoes the
    # offending input, which fails to serialise for values like Infinity (-> 500)
    # and needlessly reflects caller data back.
    errors = [{"field": ".".join(str(p) for p in e.get("loc", ()) if p != "body") or "body",
               "message": e.get("msg", "invalid"), "type": e.get("type", "invalid")}
              for e in exc.errors()]
    return JSONResponse(status_code=422, content={"error": "validation_error", "detail": errors})


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    # Last-resort safety net: structured JSON instead of a bare 500.
    _bump("unhandled_errors")
    logger.error("Unhandled exception on %s: %s", request.url.path, exc)
    return JSONResponse(status_code=500, content={"error": "internal_error",
                                                  "detail": "request could not be processed"})
