"""Inference helpers for single-order and batch refund-risk prediction."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.features import build_features
from src.train import prepare_features

RISK_THRESHOLD = 0.2

MODELS_DIR = Path("models")
CUSTOMER_SEGMENTS_PATH = Path("data/processed/customer_segments.csv")
SEGMENTER_PATH = MODELS_DIR / "segmenter.pkl"


@lru_cache(maxsize=4)
def _load_model_cached(norm_version: str) -> dict[str, Any]:
    path = MODELS_DIR / f"model_{norm_version}.pkl"
    return joblib.load(path)


def load_model(version: str = "v2") -> dict[str, Any]:
    """Load serialized model bundle ('v1' or 'v2') via joblib."""
    norm = str(version).strip().lower()
    if not norm.startswith("v"):
        norm = f"v{norm}"
    if norm not in {"v1", "v2"}:
        raise ValueError(f"Unsupported model version: {version!r}. Expected 'v1' or 'v2'.")
    return _load_model_cached(norm)


@lru_cache(maxsize=1)
def _load_customer_segments() -> pd.DataFrame:
    return pd.read_csv(CUSTOMER_SEGMENTS_PATH)


@lru_cache(maxsize=1)
def _load_segmenter() -> dict[str, Any]:
    return joblib.load(SEGMENTER_PATH)


def _attach_segment(df: pd.DataFrame) -> pd.DataFrame:
    """Attach customer segment by customer_id lookup, falling back to segmenter.pkl if unseen."""
    seg_lookup = _load_customer_segments()
    merged = df.merge(seg_lookup, on="customer_id", how="left")
    if merged["segment"].isna().any():
        bundle = _load_segmenter()
        missing_mask = merged["segment"].isna()
        x_seg = merged.loc[missing_mask, bundle["features"]]
        x_scaled = bundle["scaler"].transform(x_seg)
        clusters = bundle["kmeans"].predict(x_scaled)
        merged.loc[missing_mask, "segment"] = [
            bundle["cluster_names"][int(c)] for c in clusters
        ]
    return merged


def _build_model_matrix(orders_df: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    """Convert cleaned order rows into aligned model-ready feature matrix."""
    work = orders_df.copy()
    if "is_high_value_order" not in work.columns:
        work["is_high_value_order"] = work["order_value_inr"] > 705.0
    feat = build_features(work)
    feat = _attach_segment(feat)
    x = prepare_features(feat)
    return x.reindex(columns=feature_columns, fill_value=0)


def predict_one(order_dict: dict[str, Any], version: str = "v2") -> float:
    """Predict refund probability for a single cleaned order dictionary."""
    bundle = load_model(version)
    row_df = pd.DataFrame([order_dict])
    x = _build_model_matrix(row_df, bundle["feature_columns"])
    prob = bundle["estimator"].predict_proba(x)[:, 1][0]
    return float(prob)


def predict_batch(
    input_csv: str | Path,
    output_csv: str | Path,
    version: str = "v2",
) -> pd.DataFrame:
    """Score a CSV of cleaned orders and write refund probabilities and risk flags."""
    bundle = load_model(version)
    df = pd.read_csv(input_csv)
    x = _build_model_matrix(df, bundle["feature_columns"])
    probs = bundle["estimator"].predict_proba(x)[:, 1]

    out = df.copy()
    out["refund_risk_prob"] = probs
    out["refund_risk_pred"] = (probs >= RISK_THRESHOLD).astype(int)

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    return out


def main() -> None:
    """Smoke-check load_model('v1'/'v2'), predict_one, and predict_batch."""
    clean = pd.read_csv("data/processed/orders_clean.csv")
    sample = clean.drop(columns=["refund_requested"]).iloc[0].to_dict()

    m1 = load_model("v1")
    m2 = load_model("v2")
    assert m1["version"] == "v1" and m2["version"] == "v2"

    p1 = predict_one(sample, version="v1")
    p2 = predict_one(sample, version="v2")
    assert 0.0 <= p1 <= 1.0 and 0.0 <= p2 <= 1.0

    # Verify unseen customer fallback via segmenter.pkl works too
    unseen = dict(sample)
    unseen["customer_id"] = "C9999"
    p2_unseen = predict_one(unseen, version="v2")
    assert 0.0 <= p2_unseen <= 1.0

    # Verify predict_batch on a 5-row slice in memory/temp path
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        in_csv = Path(tmp) / "in.csv"
        out_csv = Path(tmp) / "out.csv"
        clean.drop(columns=["refund_requested"]).head(5).to_csv(in_csv, index=False)
        scored = predict_batch(in_csv, out_csv, version="v2")
        assert len(scored) == 5
        assert "refund_risk_prob" in scored.columns and "refund_risk_pred" in scored.columns

    print(f"RISK_THRESHOLD={RISK_THRESHOLD}, v1_prob={p1:.4f}, v2_prob={p2:.4f}, ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
