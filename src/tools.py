"""Agent tools for order lookup, delay compensation, refund risk, and policy search."""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

from src.predict import RISK_THRESHOLD, load_model, predict_one
from src.rag import retrieve

CLEAN_ORDERS_PATH = Path("data/processed/orders_clean.csv")
ORDER_ID_RE = re.compile(r"^ORD\d{6}$")


@lru_cache(maxsize=1)
def _load_clean_orders() -> pd.DataFrame:
    return pd.read_csv(CLEAN_ORDERS_PATH)


def _validate_and_fetch(order_id: str) -> tuple[pd.Series | None, dict[str, Any] | None]:
    oid = str(order_id).strip()
    if not ORDER_ID_RE.fullmatch(oid):
        return None, {
            "error": (
                f"Malformed order ID {order_id!r}. "
                "Order ID must be 'ORD' followed by exactly six digits (e.g., ORD000266)."
            )
        }
    df = _load_clean_orders()
    match = df[df["order_id"] == oid]
    if match.empty:
        return None, {"error": f"Order ID {oid} was not found."}
    return match.iloc[0], None


def get_order_details(order_id: str) -> dict[str, Any]:
    """Look up an order in orders_clean.csv and return key delivery and payment details."""
    row, err = _validate_and_fetch(order_id)
    if err is not None:
        return err
    assert row is not None
    promised = int(row["promised_eta_min"])
    actual = int(row["actual_delivery_min"])
    return {
        "order_id": str(row["order_id"]),
        "city": str(row["city"]),
        "payment_mode": str(row["payment_mode"]),
        "promised_eta_min": promised,
        "actual_delivery_min": actual,
        "delay_min": actual - promised,
        "order_value_inr": int(row["order_value_inr"]),
        "membership_level": str(row["membership_level"]),
    }


def check_delay_compensation(order_id: str) -> dict[str, Any]:
    """Apply policy P01 (delay >=60m: INR 100, >=30m: INR 50, else INR 0) to an order."""
    details = get_order_details(order_id)
    if "error" in details:
        return details
    delay = int(details["delay_min"])
    if delay >= 60:
        compensation = 100
    elif delay >= 30:
        compensation = 50
    else:
        compensation = 0
    return {
        "order_id": details["order_id"],
        "delay_min": delay,
        "compensation_inr": compensation,
        "policy_id": "P01",
    }


def predict_refund_risk(order_id: str) -> dict[str, Any]:
    """Build Part A features, load models/model_v2.pkl, and return refund risk vs RISK_THRESHOLD."""
    row, err = _validate_and_fetch(order_id)
    if err is not None:
        return err
    assert row is not None
    _ = load_model("v2")
    order_dict = row.drop(labels=["refund_requested"]).to_dict()
    prob = predict_one(order_dict, version="v2")
    return {
        "order_id": str(row["order_id"]),
        "risk_probability": round(float(prob), 4),
        "threshold": float(RISK_THRESHOLD),
        "is_high_risk": bool(prob >= RISK_THRESHOLD),
    }


def search_policy(query: str) -> dict[str, Any]:
    """Retrieve the top-3 matching care policy sections using Part D semantic search."""
    results = retrieve(query, k=3)
    return {
        "query": query,
        "results": results,
    }
