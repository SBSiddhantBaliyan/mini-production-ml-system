"""
Pydantic schemas for the online API.

Validation policy (what is rejected vs. tolerated)
    Rejected with HTTP 422 (malformed payload):
        * missing required fields, unknown extra fields
        * wrong types (e.g. tenure="abc"), NaN / Infinity
        * negative tenure or charges, absurd magnitudes
        * non-string / empty-structure categorical values
    Tolerated, handled by the pipeline and reported in `warnings`:
        * `TotalCharges` missing/null            -> median-imputed
        * empty-string categorical               -> treated as missing, mode-imputed
        * category never seen in training        -> one-hot encodes to all zeros
        * numeric value outside the training range -> clipped to the range
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class CustomerFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    customerID: Optional[str] = Field(default=None, max_length=64, description="Optional record id, echoed back")

    gender: str = Field(max_length=64)
    SeniorCitizen: int | str
    Partner: str = Field(max_length=64)
    Dependents: str = Field(max_length=64)
    tenure: float = Field(ge=0, le=1200, allow_inf_nan=False, description="Months with the company")
    PhoneService: str = Field(max_length=64)
    MultipleLines: str = Field(max_length=64)
    InternetService: str = Field(max_length=64)
    OnlineSecurity: str = Field(max_length=64)
    OnlineBackup: str = Field(max_length=64)
    DeviceProtection: str = Field(max_length=64)
    TechSupport: str = Field(max_length=64)
    StreamingTV: str = Field(max_length=64)
    StreamingMovies: str = Field(max_length=64)
    Contract: str = Field(max_length=64)
    PaperlessBilling: str = Field(max_length=64)
    PaymentMethod: str = Field(max_length=64)
    MonthlyCharges: float = Field(ge=0, le=100_000, allow_inf_nan=False)
    TotalCharges: Optional[float] = Field(default=None, ge=0, le=10_000_000, allow_inf_nan=False)

    @field_validator("SeniorCitizen")
    @classmethod
    def _normalise_senior(cls, v):
        """Accept 0/1 or "0"/"1" (the training data stores it as a string flag)."""
        if str(v).strip() in {"0", "1"}:
            return str(v).strip()
        raise ValueError("SeniorCitizen must be 0 or 1")


class PredictionResponse(BaseModel):
    customerID: Optional[str] = None
    churn_probability: float = Field(description="Calibrated probability of churn (Platt-scaled)")
    churn_prediction: Literal["Yes", "No"]
    decision_threshold: float
    model_version: str
    fallback_used: bool = False
    warnings: list[str] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_version: Optional[str] = None
