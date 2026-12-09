"""Feature engineering pipeline on cleaned Swiggy Care orders."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

CLEAN_ORDERS_PATH = Path("data/processed/orders_clean.csv")
FEATURES_ORDERS_PATH = Path("data/processed/orders_features.csv")

DISTANCE_BINS = [0.0, 2.0, 5.0, 8.0, 15.0]
DISTANCE_LABELS = ["0-2km", "2-5km", "5-8km", "8-15km"]
MEMBERSHIP_ORDER = {"Basic": 0, "Silver": 1, "Gold": 2}
NOMINAL_COLS = ["city_tier", "cuisine_category", "payment_mode", "weather"]
PASSTHROUGH_NUMERIC_COLS = [
    "order_hour",
    "items_count",
    "order_value_inr",
    "delivery_distance_km",
    "promised_eta_min",
    "actual_delivery_min",
    "restaurant_rating",
    "customer_age",
    "customer_tenure_days",
    "orders_last_90d",
    "avg_order_value_inr",
    "is_high_value_order",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build unscaled order features, encodings, and identifiers from cleaned orders."""
    order_date = pd.to_datetime(df["order_date"])

    feat = pd.DataFrame(
        {
            "order_id": df["order_id"],
            "customer_id": df["customer_id"],
            "order_month": order_date.dt.month,
            "order_dayofweek": order_date.dt.day_of_week,
            "is_weekend": order_date.dt.day_of_week >= 5,
        },
        index=df.index,
    )

    for col in PASSTHROUGH_NUMERIC_COLS:
        feat[col] = df[col]

    feat["delay_min"] = df["actual_delivery_min"] - df["promised_eta_min"]
    feat["delay_ratio"] = feat["delay_min"] / df["promised_eta_min"]
    feat["value_per_item"] = df["order_value_inr"] / df["items_count"]

    feat["distance_band"] = pd.cut(
        df["delivery_distance_km"],
        bins=DISTANCE_BINS,
        labels=DISTANCE_LABELS,
        include_lowest=True,
    )

    feat["membership_level_code"] = df["membership_level"].map(MEMBERSHIP_ORDER)
    if feat["membership_level_code"].isna().any():
        raise ValueError("Unexpected membership_level value outside Basic/Silver/Gold")
    feat["membership_level_code"] = feat["membership_level_code"].astype(int)

    dummies = pd.get_dummies(df[NOMINAL_COLS], prefix=NOMINAL_COLS, dtype=int)
    feat = pd.concat([feat, dummies], axis=1)

    if "refund_requested" in df.columns:
        feat["refund_requested"] = df["refund_requested"]
    return feat


def main() -> None:
    """Load cleaned orders, build features, verify invariants, and save CSV."""
    cleaned = pd.read_csv(CLEAN_ORDERS_PATH)
    features = build_features(cleaned)

    expected_cols = {
        "order_id",
        "customer_id",
        "order_month",
        "order_dayofweek",
        "is_weekend",
        "delay_min",
        "delay_ratio",
        "value_per_item",
        "distance_band",
        "membership_level_code",
        "refund_requested",
    }
    assert expected_cols.issubset(features.columns), "Missing expected engineered columns"
    assert len(features) == 4000, f"Expected 4000 rows, got {len(features)}"
    assert features.isna().sum().sum() == 0, "Feature table contains missing values"
    assert features["distance_band"].isna().sum() == 0, "distance_band has missing values"

    # Verify Basic < Silver < Gold ordering is preserved.
    code_by_level = features.groupby(cleaned["membership_level"])["membership_level_code"].first()
    assert code_by_level["Basic"] < code_by_level["Silver"] < code_by_level["Gold"]

    FEATURES_ORDERS_PATH.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(FEATURES_ORDERS_PATH, index=False)
    print(f"Saved {FEATURES_ORDERS_PATH} with shape {features.shape}")


if __name__ == "__main__":
    main()
