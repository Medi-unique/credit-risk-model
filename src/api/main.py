from __future__ import annotations

from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException

from src.api.pydantic_models import PredictionRequest, PredictionResponse
from src.predict import load_model, predict_risk_probability, recommend_loan_terms


app = FastAPI(title="Credit Risk Probability API", version="1.0.0")

model: Any = None


@app.on_event("startup")
def startup_event() -> None:
    global model  # noqa: PLW0603
    model = load_model()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    frame = pd.DataFrame([request.features])

    try:
        probability = float(predict_risk_probability(model, frame)[0])
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Prediction failed: {exc}") from exc

    risk_band = "low"
    if probability >= 0.7:
        risk_band = "high"
    elif probability >= 0.4:
        risk_band = "medium"

    recommended_amount, recommended_days = recommend_loan_terms(probability, frame)

    return PredictionResponse(
        customer_id=request.customer_id,
        risk_probability=probability,
        risk_band=risk_band,
        recommended_loan_amount=recommended_amount,
        recommended_duration_days=recommended_days,
    )
