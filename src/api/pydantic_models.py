from __future__ import annotations

from typing import Dict

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    """Model-ready customer features for a single prediction."""

    customer_id: str = Field(..., min_length=1)
    features: Dict[str, float] = Field(..., min_length=1)


class PredictionResponse(BaseModel):
    """Credit risk probability output."""

    customer_id: str
    risk_probability: float = Field(..., ge=0.0, le=1.0)
    risk_band: str
    recommended_loan_amount: float = Field(..., ge=0.0)
    recommended_duration_days: int = Field(..., ge=1)
