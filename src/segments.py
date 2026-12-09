"""Customer segmentation using K-Means on RFM-style order history."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

FEATURES_ORDERS_PATH = Path("data/processed/orders_features.csv")
MODEL_ORDERS_PATH = Path("data/processed/orders_model.csv")
CUSTOMER_SEGMENTS_PATH = Path("data/processed/customer_segments.csv")
SEGMENTER_PATH = Path("models/segmenter.pkl")

SEGMENT_FEATURES = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]
CHOSEN_K = 3


def build_customer_table(orders_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate order-level features to one row per customer_id."""
    return orders_df.groupby("customer_id", as_index=False)[SEGMENT_FEATURES].first()


def evaluate_k_range(
    customer_df: pd.DataFrame, k_values: range = range(2, 7)
) -> tuple[pd.DataFrame, StandardScaler, Any]:
    """Standardise customer features and evaluate K-Means inertia and silhouette for K=2..6."""
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(customer_df[SEGMENT_FEATURES])
    rows = []
    for k in k_values:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(x_scaled)
        rows.append(
            {
                "k": k,
                "inertia": float(km.inertia_),
                "silhouette": float(silhouette_score(x_scaled, labels)),
            }
        )
    return pd.DataFrame(rows), scaler, x_scaled


def name_clusters(customer_df: pd.DataFrame, cluster_col: str = "cluster") -> dict[int, str]:
    """Assign deterministic business names to K=3 clusters based on centroid profiles."""
    means = customer_df.groupby(cluster_col)[SEGMENT_FEATURES].mean()
    high_value_id = int(means["avg_order_value_inr"].idxmax())
    remaining = [c for c in means.index if c != high_value_id]
    frequent_id = int(means.loc[remaining, "orders_last_90d"].idxmax())
    new_id = [c for c in remaining if c != frequent_id][0]
    return {
        frequent_id: "Frequent Loyal",
        high_value_id: "High-Value",
        int(new_id): "New Occasional",
    }


def fit_and_assign_segments(
    orders_df: pd.DataFrame, k: int = CHOSEN_K
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Fit scaler + KMeans(k), assign segment names, and join onto order features."""
    customer_df = build_customer_table(orders_df)
    k_metrics, scaler, x_scaled = evaluate_k_range(customer_df)

    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    customer_df["cluster"] = kmeans.fit_predict(x_scaled)
    cluster_names = name_clusters(customer_df)
    customer_df["segment"] = customer_df["cluster"].map(cluster_names)

    customer_segments = customer_df[["customer_id", "segment"]].copy()
    orders_model = orders_df.merge(customer_segments, on="customer_id", how="left")

    cust_summary = customer_df.groupby("segment").agg(
        customers=("customer_id", "count"),
        orders_last_90d_mean=("orders_last_90d", "mean"),
        avg_order_value_inr_mean=("avg_order_value_inr", "mean"),
        customer_tenure_days_mean=("customer_tenure_days", "mean"),
    )
    order_summary = orders_model.groupby("segment").agg(
        orders=("order_id", "count"),
        refund_rate=("refund_requested", "mean"),
    )
    profile = cust_summary.join(order_summary).reset_index()
    profile["refund_rate_pct"] = profile["refund_rate"] * 100.0

    bundle = {
        "scaler": scaler,
        "kmeans": kmeans,
        "features": SEGMENT_FEATURES,
        "cluster_names": cluster_names,
    }
    return k_metrics, orders_model, customer_segments, profile, bundle


def main() -> None:
    """Run segmentation pipeline and write outputs + fitted segmenter artifact."""
    orders_df = pd.read_csv(FEATURES_ORDERS_PATH)
    k_metrics, orders_model, customer_segments, profile, bundle = fit_and_assign_segments(orders_df)

    assert len(customer_segments) == 1048, f"Expected 1048 customers, got {len(customer_segments)}"
    assert len(orders_model) == 4000, f"Expected 4000 orders, got {len(orders_model)}"
    assert orders_model["segment"].isna().sum() == 0, "Missing segment after join"

    MODEL_ORDERS_PATH.parent.mkdir(parents=True, exist_ok=True)
    SEGMENTER_PATH.parent.mkdir(parents=True, exist_ok=True)
    orders_model.to_csv(MODEL_ORDERS_PATH, index=False)
    customer_segments.to_csv(CUSTOMER_SEGMENTS_PATH, index=False)
    joblib.dump(bundle, SEGMENTER_PATH)

    print("K evaluation:")
    print(k_metrics.to_string(index=False))
    print("\nSegment profile:")
    print(profile.to_string(index=False))
    print(f"\nSaved {MODEL_ORDERS_PATH}, {CUSTOMER_SEGMENTS_PATH}, {SEGMENTER_PATH}")


if __name__ == "__main__":
    main()
