"""
Phase 4 - Empirical performance profiling
===========================================

Measures, against a REAL uvicorn server process on localhost:
    1. /predict latency percentiles (p50/p95/p99) over repeated sequential
       requests with a keep-alive connection (client-side, includes HTTP).
    2. /predict latency under concurrent clients (threads) + requests/sec.
    3. Batch scoring throughput (records/sec) in-process at several input
       sizes, and end-to-end through the CLI (includes CSV I/O).
    4. A micro-benchmark of XGBoost single-row inference with n_jobs=-1
       vs n_jobs=1 (justifies the single-thread serving setting).

Writes reports/latency_benchmark.json and reports/latency_histogram.png.
Run from the repository root:   python src/serving/benchmark.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERVING_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SERVING_DIR))
from inference import ARTIFACT_DIR, ChurnScorer  # noqa: E402  (also puts src/ on sys.path)
from data_pipeline import PROJECT_ROOT, SAMPLE_UNSEEN_CSV  # noqa: E402

PORT = 8765
URL = f"http://127.0.0.1:{PORT}"
N_WARMUP, N_SEQUENTIAL = 50, 1000
N_THREADS, N_PER_THREAD = 8, 150
REPORT_DIR = PROJECT_ROOT / "reports"


def percentiles(ms: list[float]) -> dict:
    a = np.asarray(ms)
    return {"n": int(a.size), "mean_ms": round(float(a.mean()), 3),
            "p50_ms": round(float(np.percentile(a, 50)), 3),
            "p95_ms": round(float(np.percentile(a, 95)), 3),
            "p99_ms": round(float(np.percentile(a, 99)), 3),
            "max_ms": round(float(a.max()), 3)}


def load_payloads() -> list[dict]:
    df = pd.read_csv(SAMPLE_UNSEEN_CSV)
    df = df.astype(object).where(df.notna(), None)
    return df.to_dict(orient="records")


def start_server() -> subprocess.Popen:
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app:app", "--app-dir", str(SERVING_DIR),
         "--port", str(PORT), "--log-level", "warning"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=PROJECT_ROOT)
    for _ in range(100):
        try:
            if httpx.get(f"{URL}/health", timeout=1).status_code == 200:
                return proc
        except httpx.HTTPError:
            time.sleep(0.2)
    proc.kill()
    raise RuntimeError("server did not become healthy")


def timed_post(client: httpx.Client, payload: dict) -> tuple[float, float]:
    t0 = time.perf_counter()
    r = client.post(f"{URL}/predict", json=payload)
    wall = (time.perf_counter() - t0) * 1000
    r.raise_for_status()
    return wall, float(r.headers.get("X-Response-Time-ms", "nan"))


def bench_api(payloads) -> dict:
    proc = start_server()
    try:
        with httpx.Client(timeout=10) as client:
            for i in range(N_WARMUP):
                timed_post(client, payloads[i % len(payloads)])
            seq = [timed_post(client, payloads[i % len(payloads)]) for i in range(N_SEQUENTIAL)]

        def worker(k):
            with httpx.Client(timeout=30) as c:
                return [timed_post(c, payloads[(k * 31 + i) % len(payloads)])[0] for i in range(N_PER_THREAD)]

        t0 = time.perf_counter()
        with ThreadPoolExecutor(N_THREADS) as pool:
            conc = [x for lst in pool.map(worker, range(N_THREADS)) for x in lst]
        wall = time.perf_counter() - t0
        return {
            "sequential_client_roundtrip": percentiles([s[0] for s in seq]),
            "sequential_server_side": percentiles([s[1] for s in seq]),
            "concurrent": {**percentiles(conc), "threads": N_THREADS,
                           "requests_per_sec": round(len(conc) / wall, 1)},
            "latencies_ms": [round(s[0], 3) for s in seq],
        }
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def bench_batch(payloads) -> dict:
    scorer = ChurnScorer()
    base = pd.DataFrame(payloads)
    out = {"in_process": {}}
    for n in (1_000, 10_000, 100_000):
        df = pd.concat([base] * (n // len(base) + 1), ignore_index=True).iloc[:n]
        scorer.score(df.iloc[:200])  # warm-up
        t0 = time.perf_counter()
        scorer.score(df)
        dt = time.perf_counter() - t0
        out["in_process"][str(n)] = {"seconds": round(dt, 3), "records_per_sec": round(n / dt, 1)}

    with tempfile.TemporaryDirectory() as tmp:
        big = Path(tmp) / "big.csv"
        pd.concat([base] * 500, ignore_index=True).iloc[:100_000].to_csv(big, index=False)
        t0 = time.perf_counter()
        subprocess.run([sys.executable, str(SERVING_DIR / "predict_batch.py"), "--input", str(big),
                        "--output", str(Path(tmp) / "out.csv")], check=True, capture_output=True, cwd=PROJECT_ROOT)
        dt = time.perf_counter() - t0
    out["cli_end_to_end_100k"] = {"seconds": round(dt, 3), "records_per_sec": round(100_000 / dt, 1),
                                  "note": "includes process start-up, CSV read/write and artifact load"}
    return out


def bench_threading(payloads) -> dict:
    """Single-row XGBoost inference: n_jobs=-1 vs n_jobs=1. On a 1-CPU host both are
    effectively single-threaded, so this can only show 'no difference' there."""
    scorer = ChurnScorer()
    X, _ = scorer.prepare(pd.DataFrame(payloads[:1]))
    Xt = scorer.preprocessor.transform(X)
    res = {}
    for label, n_jobs in (("n_jobs_-1", -1), ("n_jobs_1", 1)):
        model = joblib.load(ARTIFACT_DIR / "model.joblib")
        model.set_params(n_jobs=n_jobs)
        for _ in range(100):
            model.predict_proba(Xt)
        times = []
        for _ in range(1500):
            t0 = time.perf_counter()
            model.predict_proba(Xt)
            times.append((time.perf_counter() - t0) * 1000)
        res[label] = percentiles(times)
    return res


def main() -> None:
    REPORT_DIR.mkdir(exist_ok=True)
    payloads = load_payloads()
    print("benchmarking API ...")
    api = bench_api(payloads)
    print("benchmarking batch ...")
    batch = bench_batch(payloads)
    print("benchmarking threading ...")
    threading_cmp = bench_threading(payloads)

    lat = api.pop("latencies_ms")
    report = {"api": api, "batch": batch, "xgboost_single_row_threading": threading_cmp,
              "setup": {"cpu_count": os.cpu_count(), "warmup_requests": N_WARMUP, "sequential_requests": N_SEQUENTIAL,
                        "concurrent_clients": N_THREADS, "requests_per_client": N_PER_THREAD}}
    (REPORT_DIR / "latency_benchmark.json").write_text(json.dumps(report, indent=2))

    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    ax.hist(lat, bins=60, color="#2a6f97")
    for q, c in ((50, "green"), (95, "orange"), (99, "red")):
        ax.axvline(np.percentile(lat, q), color=c, ls="--", label=f"p{q} = {np.percentile(lat, q):.1f} ms")
    ax.set_xlabel("Round-trip latency (ms)"); ax.set_ylabel("Requests")
    ax.set_title(f"/predict latency, {len(lat)} sequential requests"); ax.legend()
    fig.tight_layout(); fig.savefig(REPORT_DIR / "latency_histogram.png", dpi=160); plt.close(fig)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
