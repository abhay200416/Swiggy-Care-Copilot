"""FastAPI application serving refund-risk prediction, ticket triage, and the Care Copilot agent."""
from __future__ import annotations

from typing import Any, Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from src.agent import run_agent
from src.memory import Memory
from src.predict import RISK_THRESHOLD, load_model, predict_one
from src.text import classify_ticket

MODEL_VERSION = "v2"

app = FastAPI(
    title="Swiggy Care Copilot API",
    version="0.1.0",
    description="Refund-risk prediction, ticket triage, and policy-grounded care agent.",
)

SESSIONS: dict[str, Memory] = {}


class OrderRiskRequest(BaseModel):
    """Cleaned order payload matching predict_one input schema."""

    order_id: str = Field(..., min_length=1)
    customer_id: str = Field(..., min_length=1)
    order_date: str = Field(..., min_length=1)
    order_hour: int = Field(..., ge=0, le=23)
    city: str = Field(..., min_length=1)
    city_tier: Literal["Metro", "Tier-2"]
    cuisine_category: Literal[
        "North Indian", "South Indian", "Biryani", "Fast Food", "Desserts", "Chinese"
    ]
    membership_level: Literal["Basic", "Silver", "Gold"]
    payment_mode: Literal["UPI", "Card", "Cash on Delivery", "Wallet"]
    weather: Literal["Clear", "Rain"]
    items_count: int = Field(..., ge=1)
    order_value_inr: float = Field(..., gt=0)
    delivery_distance_km: float = Field(..., gt=0)
    promised_eta_min: int = Field(..., gt=0)
    actual_delivery_min: int = Field(..., gt=0)
    restaurant_rating: float = Field(..., ge=1.0, le=5.0)
    customer_age: float = Field(..., ge=1.0, le=120.0)
    customer_tenure_days: int = Field(..., ge=0)
    orders_last_90d: int = Field(..., ge=0)
    avg_order_value_inr: float = Field(..., gt=0)
    is_high_value_order: bool | None = None

    @field_validator("order_date")
    @classmethod
    def validate_order_date(cls, value: str) -> str:
        try:
            pd.to_datetime(value)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid order_date: {value!r}") from exc
        return value


class TriageRequest(BaseModel):
    """Support ticket classification payload."""

    ticket_text: str = Field(..., min_length=1)

    @field_validator("ticket_text")
    @classmethod
    def validate_non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("ticket_text must not be blank.")
        return value


class AskRequest(BaseModel):
    """Conversational agent query payload."""

    message: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1)

    @field_validator("message", "session_id")
    @classmethod
    def validate_non_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Field must not be blank.")
        return value
        
@app.get("/")
def root() -> str:
    return "Swiggy Care Copilot API"


@app.get("/health")
def health() -> dict[str, Any]:
    """Return service status and active refund-risk model version."""
    _ = load_model(MODEL_VERSION)
    return {
        "status": "ok",
        "model_version": MODEL_VERSION,
        "risk_threshold": RISK_THRESHOLD,
    }


@app.post("/predict-risk")
def predict_risk(payload: OrderRiskRequest) -> dict[str, Any]:
    """Predict refund probability and risk flag for a single cleaned order."""
    try:
        prob = predict_one(payload.model_dump(), version=MODEL_VERSION)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "order_id": payload.order_id,
        "risk_probability": round(prob, 4),
        "risk_threshold": RISK_THRESHOLD,
        "is_high_risk": prob >= RISK_THRESHOLD,
    }


@app.post("/triage")
def triage(payload: TriageRequest) -> dict[str, Any]:
    """Classify support ticket text into a care category and confidence score."""
    category, confidence = classify_ticket(payload.ticket_text)
    return {
        "category": category,
        "confidence": round(confidence, 4),
    }


@app.post("/ask")
def ask(payload: AskRequest) -> dict[str, Any]:
    """Run the stateful Care Copilot agent for a given session_id."""
    session = SESSIONS.setdefault(payload.session_id, Memory())
    result = run_agent(payload.message, session)
    return {
        "session_id": payload.session_id,
        "answer": result["answer"],
        "trace": result["trace"],
    }
