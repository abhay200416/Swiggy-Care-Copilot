"""Data loading, raw audit, EDA summaries, and cleaning for orders and tickets."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

RAW_ORDERS_PATH = Path("data/raw/orders.csv")
RAW_TICKETS_PATH = Path("data/raw/tickets.csv")
CLEAN_ORDERS_PATH = Path("data/processed/orders_clean.csv")


def read_orders(path: str | Path = RAW_ORDERS_PATH) -> pd.DataFrame:
    """Load orders CSV into a DataFrame."""
    return pd.read_csv(path)


def read_tickets(path: str | Path = RAW_TICKETS_PATH) -> pd.DataFrame:
    """Load support tickets CSV into a DataFrame."""
    return pd.read_csv(path)


def audit_orders(df: pd.DataFrame) -> dict[str, Any]:
    """Return shape, column dtypes, missing counts, duplicate count, and numeric describe()."""
    return {
        "shape": df.shape,
        "dtypes": df.dtypes,
        "missing_counts": df.isna().sum(),
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_summary": df.select_dtypes(include="number").describe(),
    }


def compute_eda(df: pd.DataFrame) -> dict[str, Any]:
    """Compute EDA metrics (a)-(d) on an orders DataFrame."""
    target_cols = [
        "order_value_inr",
        "delivery_distance_km",
        "actual_delivery_min",
        "restaurant_rating",
    ]
    five_num_rows = []
    outlier_rows = []
    for col in target_cols:
        s = df[col].dropna()
        q1 = float(s.quantile(0.25))
        med = float(s.quantile(0.50))
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        below = int((s < lower).sum())
        above = int((s > upper).sum())
        five_num_rows.append(
            {
                "column": col,
                "min": float(s.min()),
                "Q1": q1,
                "median": med,
                "Q3": q3,
                "max": float(s.max()),
                "skew": float(s.skew()),
            }
        )
        outlier_rows.append(
            {
                "column": col,
                "Q1": q1,
                "Q3": q3,
                "IQR": iqr,
                "lower_fence": lower,
                "upper_fence": upper,
                "below_lower": below,
                "above_upper": above,
                "total_outliers": below + above,
            }
        )

    corr_series = (
        df.select_dtypes(include="number")
        .corr()["refund_requested"]
        .drop("refund_requested")
    )
    corr_df = (
        corr_series.to_frame(name="correlation")
        .assign(abs_correlation=lambda x: x["correlation"].abs())
        .sort_values("abs_correlation", ascending=False)
    )

    refund_rates = {}
    for group_col in ["city_tier", "payment_mode", "weather"]:
        grouped = (
            df.groupby(group_col)["refund_requested"]
            .agg(orders="count", refunds="sum", refund_rate="mean")
            .assign(refund_rate_pct=lambda x: x["refund_rate"] * 100.0)
        )
        refund_rates[group_col] = grouped

    return {
        "five_number_summary": pd.DataFrame(five_num_rows),
        "outliers": pd.DataFrame(outlier_rows),
        "correlations": corr_df,
        "refund_rates": refund_rates,
    }


def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Deduplicate, parse dates, impute missing ratings/ages, and flag IQR order-value outliers."""
    cleaned = df.drop_duplicates(keep="first").reset_index(drop=True).copy()
    cleaned["order_date"] = pd.to_datetime(cleaned["order_date"], format="%d-%m-%Y")

    # Computed on all deduplicated rows by design (known simplification for Part A).
    cleaned["restaurant_rating"] = cleaned["restaurant_rating"].fillna(
        cleaned["restaurant_rating"].median()
    )
    cleaned["customer_age"] = cleaned["customer_age"].fillna(
        cleaned["customer_age"].median()
    )

    q1 = cleaned["order_value_inr"].quantile(0.25)
    q3 = cleaned["order_value_inr"].quantile(0.75)
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr
    cleaned["is_high_value_order"] = (
        (cleaned["order_value_inr"] < lower_fence)
        | (cleaned["order_value_inr"] > upper_fence)
    )

    return cleaned


def main() -> None:
    """Run raw audit, clean orders, verify invariants, and write orders_clean.csv."""
    raw_orders = read_orders(RAW_ORDERS_PATH)
    audit = audit_orders(raw_orders)
    assert audit["shape"] == (4080, 21), f"Unexpected raw shape: {audit['shape']}"
    assert audit["duplicate_rows"] == 80, f"Unexpected duplicate count: {audit['duplicate_rows']}"

    cleaned = clean_orders(raw_orders)
    assert len(cleaned) == 4000, f"Expected 4000 rows, got {len(cleaned)}"
    assert cleaned.isna().sum().sum() == 0, "Cleaned orders contain missing values"
    assert cleaned["order_id"].is_unique, "Cleaned orders contain duplicate order_id"
    assert pd.api.types.is_datetime64_any_dtype(cleaned["order_date"])
    assert pd.api.types.is_bool_dtype(cleaned["is_high_value_order"])

    CLEAN_ORDERS_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(CLEAN_ORDERS_PATH, index=False)
    print(f"Saved {CLEAN_ORDERS_PATH} with shape {cleaned.shape}")


if __name__ == "__main__":
    main()
