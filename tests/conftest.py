"""Test configuration: make src/ and src/serving/ importable and make sure
trained artifacts exist (training takes only a few seconds)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "src" / "serving"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def _ensure_artifacts():
    """Train if artifacts are missing. Must run at conftest import time: test modules
    import the API at collection, and the API loads artifacts when it is imported."""
    needed = ["preprocessor.joblib", "model.joblib", "calibrator.joblib", "model_meta.json",
              "reference_train.csv.gz"]
    if not all((ROOT / "artifacts" / n).exists() for n in needed) \
            or not (ROOT / "data" / "sample_unseen_customers.csv").exists():
        import train
        train.main()


_ensure_artifacts()


@pytest.fixture(scope="session")
def valid_payload():
    return {
        "customerID": "T-1", "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
        "tenure": 1, "PhoneService": "No", "MultipleLines": "No phone service", "InternetService": "DSL",
        "OnlineSecurity": "No", "OnlineBackup": "Yes", "DeviceProtection": "No", "TechSupport": "No",
        "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": 29.85, "TotalCharges": 29.85,
    }
