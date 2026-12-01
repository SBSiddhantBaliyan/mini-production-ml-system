"""
Phase 3 - Batch inference path (production-style CLI)
=======================================================

Scores an unseen customer file with vectorised inference, streaming the
input in chunks so memory stays flat for large files, and writes one
output row per input row with the record ID.

Usage (from the repository root)
    python src/serving/predict_batch.py \
        --input data/sample_unseen_customers.csv \
        --output reports/batch_predictions.csv

Output columns
    <id column>, churn_probability, churn_prediction, fallback_used, warnings

Exit codes
    0 success | 2 input file missing | 3 required feature columns missing
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd

from inference import ChurnScorer, SRC_DIR  # noqa: F401  (inference puts src/ on sys.path)

from data_pipeline import ID_COL  # noqa: E402

logger = logging.getLogger("predict-batch")


def run(input_path: Path, output_path: Path, id_col: str = ID_COL, chunk_size: int = 50_000,
        scorer: ChurnScorer | None = None) -> dict:
    scorer = scorer or ChurnScorer()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        output_path.unlink()

    start = time.perf_counter()
    rows = fallbacks = flagged = 0
    for i, chunk in enumerate(pd.read_csv(input_path, chunksize=chunk_size)):
        scored = scorer.score(chunk)  # raises ValueError if required columns are absent
        if id_col in chunk.columns:
            ids = chunk[id_col].reset_index(drop=True)
        else:
            ids = pd.Series(range(rows, rows + len(chunk)), name=id_col)
            if i == 0:
                logger.warning("ID column '%s' not found; using row numbers as record ids", id_col)
        result = pd.concat([ids.rename(id_col), scored.drop(columns=["model_version"])], axis=1)
        result["warnings"] = result["warnings"].map(lambda w: ";".join(w))
        result.to_csv(output_path, mode="a", header=(i == 0), index=False)
        rows += len(chunk)
        fallbacks += int(scored["fallback_used"].sum())
        flagged += int((scored["warnings"].map(len) > 0).sum())
        logger.info("chunk %d scored (%d rows so far)", i + 1, rows)

    elapsed = time.perf_counter() - start
    summary = {
        "rows": rows, "seconds": round(elapsed, 3),
        "records_per_sec": round(rows / elapsed, 1) if elapsed > 0 else None,
        "rows_with_warnings": flagged, "fallback_rows": fallbacks,
        "output": str(output_path),
    }
    logger.info("done: %s", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Batch churn scoring")
    parser.add_argument("--input", required=True, type=Path, help="CSV of customers to score")
    parser.add_argument("--output", required=True, type=Path, help="CSV to write predictions to")
    parser.add_argument("--id-col", default=ID_COL, help="record id column (default: customerID)")
    parser.add_argument("--chunk-size", type=int, default=50_000)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not args.input.exists():
        logger.error("input file not found: %s", args.input)
        return 2
    try:
        run(args.input, args.output, args.id_col, args.chunk_size)
    except ValueError as exc:
        logger.error("cannot score input: %s", exc)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
