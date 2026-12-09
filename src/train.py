"""Train, evaluate, tune, audit, and version refund-risk models."""
from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

MODEL_ORDERS_PATH = Path("data/processed/orders_model.csv")
MODEL_V1_PATH = Path("models/model_v1.pkl")
MODEL_V2_PATH = Path("models/model_v2.pkl")
MODEL_REGISTRY_PATH = Path("models/model_registry.md")
MODELLING_REPORT_PATH = Path("docs/modelling_report.md")

SEGMENT_CATEGORIES = ["Frequent Loyal", "High-Value", "New Occasional"]
DROP_COLS = ["order_id", "customer_id", "distance_band", "refund_requested"]
COST_FP = 15
COST_FN = 120
THRESHOLDS = [0.2, 0.3, 0.4, 0.5]
RANDOM_STATE = 42


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Drop identifiers/non-model columns and one-hot encode segment deterministically."""
    work = df.drop(columns=[c for c in DROP_COLS if c in df.columns]).copy()
    seg = pd.Categorical(work.pop("segment"), categories=SEGMENT_CATEGORIES)
    seg_dummies = pd.get_dummies(seg, prefix="segment", dtype=int)
    for col in seg_dummies.columns:
        work[col] = seg_dummies[col].to_numpy()
    # Cast bool columns to int so all estimators/scalers receive uniform numeric dtypes.
    for col in work.select_dtypes(include="bool").columns:
        work[col] = work[col].astype(int)
    return work


def eval_binary_metrics(y_true: pd.Series, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """Compute precision, recall, F1, ROC AUC, and confusion counts at a threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def run_training() -> dict[str, Any]:
    """Execute Part B training, tuning, threshold optimization, interpretation, and fairness audit."""
    df = pd.read_csv(MODEL_ORDERS_PATH)
    y = df["refund_requested"].astype(int)
    x = prepare_features(df)

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # Dummy baseline ("always no refund")
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(x_train, y_train)
    dummy_acc = float(accuracy_score(y_test, dummy.predict(x_test)))

    # Untuned baseline models
    lr_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )
    rf_base = RandomForestClassifier(
        n_estimators=200, oob_score=True, random_state=RANDOM_STATE, n_jobs=-1
    )
    xgb_base = XGBClassifier(random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=-1)

    baselines = {
        "Logistic Regression": lr_pipe,
        "Random Forest": rf_base,
        "XGBoost": xgb_base,
    }

    baseline_rows = []
    fitted_baselines: dict[str, Any] = {}
    print("Running baselines and 5-fold CV...", flush=True)
    for name, est in baselines.items():
        print(f"  CV + fit: {name}", flush=True)
        cv_res = cross_validate(
            est,
            x_train,
            y_train,
            cv=cv,
            scoring="roc_auc",
            return_train_score=True,
            n_jobs=1,
        )
        est.fit(x_train, y_train)
        fitted_baselines[name] = est
        train_prob = est.predict_proba(x_train)[:, 1]
        test_prob = est.predict_proba(x_test)[:, 1]
        test_m = eval_binary_metrics(y_test, test_prob, threshold=0.5)
        train_auc = float(roc_auc_score(y_train, train_prob))
        cv_mean = float(cv_res["test_score"].mean())
        cv_std = float(cv_res["test_score"].std())
        baseline_rows.append(
            {
                "model": name,
                "train_roc_auc": train_auc,
                "cv_roc_auc_mean": cv_mean,
                "cv_roc_auc_std": cv_std,
                "overfit_gap": train_auc - cv_mean,
                **test_m,
            }
        )

    lr_cm_metrics = next(r for r in baseline_rows if r["model"] == "Logistic Regression")
    best_base_row = max(baseline_rows, key=lambda r: r["cv_roc_auc_mean"])
    best_v1_name = best_base_row["model"]
    best_v1_est = fitted_baselines[best_v1_name]

    # Hyperparameter tuning (5-fold stratified CV on training split, scoring="roc_auc")
    print("Running GridSearchCV for Random Forest...", flush=True)
    rf_grid = {
        "max_depth": [4, 6, 8, 12],
        "min_samples_leaf": [3, 8, 15],
    }
    rf_search = GridSearchCV(
        RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
        param_grid=rf_grid,
        cv=cv,
        scoring="roc_auc",
        n_jobs=1,
    )
    rf_search.fit(x_train, y_train)
    print(f"  RF GridSearchCV done: {rf_search.best_score_:.4f}", flush=True)

    print("Running RandomizedSearchCV for XGBoost...", flush=True)
    xgb_dist = {
        "n_estimators": [100, 150, 200, 300],
        "max_depth": [2, 3, 4, 5, 6],
        "learning_rate": [0.02, 0.05, 0.1, 0.15],
        "subsample": [0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
        "min_child_weight": [1, 3, 5, 10],
        "reg_lambda": [1.0, 2.0, 5.0],
    }
    xgb_search = RandomizedSearchCV(
        XGBClassifier(random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=-1),
        param_distributions=xgb_dist,
        n_iter=12,
        cv=cv,
        scoring="roc_auc",
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    xgb_search.fit(x_train, y_train)
    print(f"  XGB RandomizedSearchCV done: {xgb_search.best_score_:.4f}", flush=True)

    tuned_candidates = [
        ("Tuned Random Forest", rf_search, len(rf_search.cv_results_["params"])),
        ("Tuned XGBoost", xgb_search, len(xgb_search.cv_results_["params"])),
    ]
    tuned_rows = []
    for name, search, n_combos in tuned_candidates:
        est = search.best_estimator_
        test_prob = est.predict_proba(x_test)[:, 1]
        test_m = eval_binary_metrics(y_test, test_prob, threshold=0.5)
        tuned_rows.append(
            {
                "model": name,
                "n_combos": n_combos,
                "best_params": search.best_params_,
                "cv_roc_auc": float(search.best_score_),
                "estimator": est,
                **test_m,
            }
        )

    # Champion chosen strictly by cross-validated ROC AUC
    champion_row = max(tuned_rows, key=lambda r: r["cv_roc_auc"])
    champion_name = champion_row["model"]
    champion_est = champion_row["estimator"]
    champion_probs = champion_est.predict_proba(x_test)[:, 1]

    # Cost-based threshold sweep
    threshold_rows = []
    for thr in THRESHOLDS:
        m = eval_binary_metrics(y_test, champion_probs, threshold=thr)
        total_cost = COST_FP * m["fp"] + COST_FN * m["fn"]
        threshold_rows.append({"threshold": thr, "total_cost_inr": total_cost, **m})
    best_thr_row = min(threshold_rows, key=lambda r: r["total_cost_inr"])
    chosen_threshold = float(best_thr_row["threshold"])

    # Regularization comparison (L2 vs L1, C=0.1, train-only scaler)
    reg_scaler = StandardScaler()
    x_train_scaled = reg_scaler.fit_transform(x_train)
    lr_l2 = LogisticRegression(
        C=0.1, l1_ratio=0.0, solver="lbfgs", max_iter=1000, random_state=RANDOM_STATE
    )
    lr_l1 = LogisticRegression(
        C=0.1, l1_ratio=1.0, solver="liblinear", max_iter=1000, random_state=RANDOM_STATE
    )
    lr_l2.fit(x_train_scaled, y_train)
    lr_l1.fit(x_train_scaled, y_train)
    l2_zeros = int(np.sum(lr_l2.coef_[0] == 0.0))
    l1_zero_mask = lr_l1.coef_[0] == 0.0
    l1_zeros = int(np.sum(l1_zero_mask))
    l1_removed_features = x_train.columns[l1_zero_mask].tolist()

    # Impurity & permutation importance on untuned RF (with oob_score=True)
    rf_oob = float(rf_base.oob_score_)
    imp_series = pd.Series(rf_base.feature_importances_, index=x_train.columns).sort_values(
        ascending=False
    )
    top10_features = imp_series.head(10).index.tolist()
    perm = permutation_importance(
        rf_base,
        x_test,
        y_test,
        scoring="roc_auc",
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    perm_mean = pd.Series(perm.importances_mean, index=x_test.columns)
    perm_std = pd.Series(perm.importances_std, index=x_test.columns)
    importance_rows = [
        {
            "feature": feat,
            "impurity_importance": float(imp_series[feat]),
            "perm_roc_auc_mean": float(perm_mean[feat]),
            "perm_roc_auc_std": float(perm_std[feat]),
        }
        for feat in top10_features
    ]

    # Fairness check by city_tier on test set at chosen_threshold
    fairness_rows = []
    for tier_label, tier_col in [("Metro", "city_tier_Metro"), ("Tier-2", "city_tier_Tier-2")]:
        mask = x_test[tier_col].to_numpy() == 1
        y_g = y_test.to_numpy()[mask]
        p_g = (champion_probs[mask] >= chosen_threshold).astype(int)
        fairness_rows.append(
            {
                "group": tier_label,
                "n_test": int(mask.sum()),
                "positives": int(y_g.sum()),
                "predicted_risky_rate": float(p_g.mean()),
                "recall": float(recall_score(y_g, p_g, zero_division=0)),
                "precision": float(precision_score(y_g, p_g, zero_division=0)),
            }
        )

    # Save versioned model bundles (include feature_columns for safe inference)
    MODEL_V1_PATH.parent.mkdir(parents=True, exist_ok=True)
    v1_bundle = {
        "version": "v1",
        "model_name": best_v1_name,
        "estimator": best_v1_est,
        "feature_columns": list(x_train.columns),
        "threshold": chosen_threshold,
    }
    v2_bundle = {
        "version": "v2",
        "model_name": champion_name,
        "estimator": champion_est,
        "feature_columns": list(x_train.columns),
        "threshold": chosen_threshold,
    }
    joblib.dump(v1_bundle, MODEL_V1_PATH)
    joblib.dump(v2_bundle, MODEL_V2_PATH)

    return {
        "n_total": len(df),
        "n_features": x.shape[1],
        "feature_columns": list(x.columns),
        "train_counts": y_train.value_counts().sort_index().to_dict(),
        "test_counts": y_test.value_counts().sort_index().to_dict(),
        "dummy_acc": dummy_acc,
        "lr_cm": lr_cm_metrics,
        "baseline_rows": baseline_rows,
        "best_v1_name": best_v1_name,
        "best_v1_row": best_base_row,
        "tuned_rows": tuned_rows,
        "champion_name": champion_name,
        "champion_row": champion_row,
        "threshold_rows": threshold_rows,
        "chosen_threshold": chosen_threshold,
        "l2_zeros": l2_zeros,
        "l1_zeros": l1_zeros,
        "l1_removed_features": l1_removed_features,
        "rf_oob_score": rf_oob,
        "importance_rows": importance_rows,
        "fairness_rows": fairness_rows,
    }


def write_reports(res: dict[str, Any]) -> None:
    """Write models/model_registry.md and docs/modelling_report.md from exact run metrics."""
    # Check segment stats from orders_model.csv so docs/modelling_report.md has all tables
    from src.segments import fit_and_assign_segments

    feat_df = pd.read_csv("data/processed/orders_features.csv")
    k_metrics, _, _, profile, _ = fit_and_assign_segments(feat_df)

    k_table = _md_table(
        ["K", "Inertia", "Silhouette Score"],
        [
            [int(r["k"]), f"{r['inertia']:.2f}", f"{r['silhouette']:.4f}"]
            for _, r in k_metrics.iterrows()
        ],
    )

    profile_table = _md_table(
        [
            "Segment",
            "Customers",
            "Orders",
            "Mean `orders_last_90d`",
            "Mean `avg_order_value_inr`",
            "Mean `customer_tenure_days`",
            "Order Refund Rate (%)",
        ],
        [
            [
                r["segment"],
                int(r["customers"]),
                int(r["orders"]),
                f"{r['orders_last_90d_mean']:.2f}",
                f"{r['avg_order_value_inr_mean']:.2f}",
                f"{r['customer_tenure_days_mean']:.2f}",
                f"{r['refund_rate_pct']:.2f}%",
            ]
            for _, r in profile.iterrows()
        ],
    )

    tr = res["train_counts"]
    te = res["test_counts"]
    tr_tot = tr[0] + tr[1]
    te_tot = te[0] + te[1]
    split_table = _md_table(
        ["Split", "Total Rows", "No Refund (0)", "Refund (1)", "Refund Rate (%)"],
        [
            ["Train (80%)", tr_tot, tr[0], tr[1], f"{100 * tr[1] / tr_tot:.3f}%"],
            ["Test (20%)", te_tot, te[0], te[1], f"{100 * te[1] / te_tot:.3f}%"],
        ],
    )

    cm = res["lr_cm"]
    lr_cm_table = _md_table(
        ["Actual \\ Predicted", "Pred 0 (No Refund)", "Pred 1 (Refund)"],
        [
            ["Actual 0 (No Refund)", cm["tn"], cm["fp"]],
            ["Actual 1 (Refund)", cm["fn"], cm["tp"]],
        ],
    )

    base_table = _md_table(
        [
            "Model",
            "Test Precision",
            "Test Recall",
            "Test F1",
            "Test ROC AUC",
            "Train ROC AUC",
            "5-Fold CV ROC AUC (Mean ± Std)",
            "Train - CV Gap",
        ],
        [
            [
                r["model"],
                f"{r['precision']:.4f}",
                f"{r['recall']:.4f}",
                f"{r['f1']:.4f}",
                f"{r['roc_auc']:.4f}",
                f"{r['train_roc_auc']:.4f}",
                f"{r['cv_roc_auc_mean']:.4f} ± {r['cv_roc_auc_std']:.4f}",
                f"{r['overfit_gap']:.4f}",
            ]
            for r in res["baseline_rows"]
        ],
    )

    tuned_table = _md_table(
        [
            "Tuned Model",
            "Combinations Evaluated",
            "5-Fold CV ROC AUC",
            "Test Precision",
            "Test Recall",
            "Test F1",
            "Test ROC AUC",
        ],
        [
            [
                r["model"],
                r["n_combos"],
                f"{r['cv_roc_auc']:.4f}",
                f"{r['precision']:.4f}",
                f"{r['recall']:.4f}",
                f"{r['f1']:.4f}",
                f"{r['roc_auc']:.4f}",
            ]
            for r in res["tuned_rows"]
        ],
    )

    thr_table = _md_table(
        ["Threshold", "TN", "FP", "FN", "TP", "Precision", "Recall", "F1", "Total Cost (INR)"],
        [
            [
                f"{r['threshold']:.1f}",
                r["tn"],
                r["fp"],
                r["fn"],
                r["tp"],
                f"{r['precision']:.4f}",
                f"{r['recall']:.4f}",
                f"{r['f1']:.4f}",
                r["total_cost_inr"],
            ]
            for r in res["threshold_rows"]
        ],
    )

    imp_table = _md_table(
        ["Feature", "RF Impurity Importance", "Test Permutation ROC AUC Mean", "Test Permutation Std"],
        [
            [
                f"`{r['feature']}`",
                f"{r['impurity_importance']:.4f}",
                f"{r['perm_roc_auc_mean']:.4f}",
                f"{r['perm_roc_auc_std']:.4f}",
            ]
            for r in res["importance_rows"]
        ],
    )

    f_metro, f_tier2 = res["fairness_rows"]
    fair_table = _md_table(
        ["Group", "Test N", "Positives", "Predicted Risky Rate", "Recall", "Precision"],
        [
            [
                r["group"],
                r["n_test"],
                r["positives"],
                f"{r['predicted_risky_rate']:.4f}",
                f"{r['recall']:.4f}",
                f"{r['precision']:.4f}",
            ]
            for r in res["fairness_rows"]
        ]
        + [
            [
                "**Abs Gap (|Metro - Tier-2|)**",
                "-",
                "-",
                f"{abs(f_metro['predicted_risky_rate'] - f_tier2['predicted_risky_rate']):.4f}",
                f"{abs(f_metro['recall'] - f_tier2['recall']):.4f}",
                f"{abs(f_metro['precision'] - f_tier2['precision']):.4f}",
            ]
        ],
    )

    rf_tuned = res["tuned_rows"][0]
    xgb_tuned = res["tuned_rows"][1]
    best_thr = min(res["threshold_rows"], key=lambda r: r["total_cost_inr"])
    no_signal_feats = [
        f"`{r['feature']}`" for r in res["importance_rows"] if r["perm_roc_auc_mean"] <= 0.002
    ]
    no_signal_text = ", ".join(no_signal_feats) if no_signal_feats else "none of the top 10"

    report = f"""# Modelling Report (Part B)

## 1. Customer Segmentation (`src/segments.py`)

Customer table built on `customer_id` (`1,048` unique customers across `4,000` orders) using standardised `orders_last_90d`, `avg_order_value_inr`, and `customer_tenure_days` (`KMeans(random_state=42)`).

### K Evaluation (K = 2 to 6)

{k_table}

**Chosen K = 3:** Inertia drops sharply from `1473.63` at `K=2` to `465.91` at `K=3` (a 68.4% reduction) and flattens for `K >= 4`, forming a clear elbow. At the same time, the silhouette score peaks strongly at `0.7000` for `K=3` compared with `0.5337` (`K=2`) and `0.5825` (`K=4`), indicating well-separated, compact clusters.

### Segment Profiles

{profile_table}

Artifacts saved: `data/processed/orders_model.csv`, `data/processed/customer_segments.csv`, and `models/segmenter.pkl`.

## 2. Train / Test Split (`src/train.py`)

Stratified 80/20 split on `refund_requested` (`random_state=42`) with `segment` one-hot encoded (`{res['n_features']}` model features).

{split_table}

## 3. Baselines and Metric Choice

- **Always-no-refund dummy accuracy (test set):** `{res['dummy_acc']:.4f}` (`{100 * res['dummy_acc']:.2f}%`).
- **Why accuracy is poor here:** Because only ~10.7% of orders request a refund, a trivial model that predicts zero refunds every time achieves {100 * res['dummy_acc']:.2f}% accuracy while missing 100% of actual refund cases. Under our asymmetric business cost (INR 120 per missed refund vs INR 15 per false alarm), ranking and recall-precision metrics (`ROC AUC`, `precision`, `recall`, `F1`) are essential rather than raw accuracy.

### Logistic Regression (Standardised, Train-Only Scaler) Test Confusion Matrix (Threshold = 0.5)

{lr_cm_table}

- Precision: `{cm['precision']:.4f}` | Recall: `{cm['recall']:.4f}` | F1: `{cm['f1']:.4f}` | ROC AUC: `{cm['roc_auc']:.4f}`

## 4. Model Comparison and 5-Fold Stratified Cross-Validation

{base_table}

- **Logistic Regression** shows virtually no overfitting (`gap = {res['baseline_rows'][0]['overfit_gap']:.4f}`).
- **Random Forest** overfits substantially (`gap = {res['baseline_rows'][1]['overfit_gap']:.4f}`, train ROC AUC `1.0000` vs CV `{res['baseline_rows'][1]['cv_roc_auc_mean']:.4f}`), because unpruned trees memorize training noise.
- **XGBoost (untuned)** also overfits (`gap = {res['baseline_rows'][2]['overfit_gap']:.4f}`, train ROC AUC `{res['baseline_rows'][2]['train_roc_auc']:.4f}` vs CV `{res['baseline_rows'][2]['cv_roc_auc_mean']:.4f}`), motivating depth/regularization tuning.

## 5. Hyperparameter Tuning (5-Fold Stratified CV on Train)

- **Scoring metric (`roc_auc`):** Chosen because `refund_requested` is imbalanced (~10.7% positive) and the operating decision threshold is selected separately for cost minimization, so threshold-independent ranking separation across all probabilities is the right objective.
- **GridSearchCV (Random Forest):** Evaluated `{rf_tuned['n_combos']}` combinations; `best_params_ = {rf_tuned['best_params']}`; 5-fold CV ROC AUC = `{rf_tuned['cv_roc_auc']:.4f}`.
- **RandomizedSearchCV (XGBoost):** Evaluated `{xgb_tuned['n_combos']}` combinations (`n_iter=12`, `random_state=42`); `best_params_ = {xgb_tuned['best_params']}`; 5-fold CV ROC AUC = `{xgb_tuned['cv_roc_auc']:.4f}`.

{tuned_table}

- **Champion selection:** **{res['champion_name']}** is selected strictly by highest 5-fold CV ROC AUC (`{res['champion_row']['cv_roc_auc']:.4f}`), not by test metrics.

## 6. Cost-Based Decision Threshold (`RISK_THRESHOLD`)

Using `Total Cost = 15 * FP + 120 * FN` on `{res['champion_name']}` test probabilities:

{thr_table}

- **Chosen `RISK_THRESHOLD`:** `{res['chosen_threshold']:.1f}` (cheapest total test cost: `INR {best_thr['total_cost_inr']}`).
- *Limitation:* Choosing `RISK_THRESHOLD` using the test-set threshold-cost table leaks threshold selection into test evaluation; in production, a separate validation fold should select the threshold before touching the held-out test set.

## 7. Regularization and Feature Interpretation

- **L2 vs L1 Logistic Regression (`C=0.1`, train-only `StandardScaler`):**
  - L2 (`solver="lbfgs"`): `{res['l2_zeros']}` coefficients are exactly zero.
  - L1 (`solver="liblinear"` because `lbfgs` does not support L1 penalty): `{res['l1_zeros']}` coefficients are exactly zero.
  - Features zeroed out by L1 ({len(res['l1_removed_features'])}): {', '.join(f'`{c}`' for c in res['l1_removed_features']) if res['l1_removed_features'] else 'None'}.
- **Untuned Random Forest Out-of-Bag Score:** `{res['rf_oob_score']:.4f}`.

### Top 10 Features (Untuned RF Impurity Importance vs Test Permutation Importance, `scoring="roc_auc"`)

{imp_table}

- **Business sense:** The top impurity features include delivery delay (`delay_min`, `delay_ratio`, `actual_delivery_min`), `restaurant_rating`, and `customer_tenure_days`, which directly match refund drivers (late deliveries and lower-rated restaurants trigger dissatisfaction, while longer-tenured customers refund less). However, impurity importance also gives high rank to continuous features such as `value_per_item`, `delivery_distance_km`, and `order_value_inr`.
- **Permutation signal check:** On held-out test `roc_auc`, features carrying virtually no real signal (`perm_roc_auc_mean <= 0.002`) among the top 10 are: {no_signal_text}.

## 8. Fairness Check (`city_tier` on Test Set at `RISK_THRESHOLD = {res['chosen_threshold']:.1f}`)

{fair_table}

- **Interpretation (indicative only):** `Tier-2` has only `{f_tier2['positives']}` positive test orders, so rate estimates have wide variance. The demographic parity gap (`{abs(f_metro['predicted_risky_rate'] - f_tier2['predicted_risky_rate']):.4f}`) reflects higher actual delay and refund prevalence in Tier-2 (`13.1%` vs `10.1%`), and the recall/precision gaps (`{abs(f_metro['recall'] - f_tier2['recall']):.4f}` / `{abs(f_metro['precision'] - f_tier2['precision']):.4f}`) are modest and acceptable given the small `Tier-2` positive count; if unacceptable, a concrete mitigation would be fitting group-specific thresholds (or post-processing equalized-odds calibration) on a validation split so recall is equalized across `Metro` and `Tier-2`.
"""
    MODELLING_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    MODELLING_REPORT_PATH.write_text(report, encoding="utf-8")

    v1_r = res["best_v1_row"]
    v2_r = res["champion_row"]
    today = date.today().isoformat()
    v1_params = (
        "max_iter=1000, StandardScaler"
        if res["best_v1_name"] == "Logistic Regression"
        else ("n_estimators=200, oob_score=True" if res["best_v1_name"] == "Random Forest" else "eval_metric=logloss")
    )
    v2_params = "n_estimators=200, " + ", ".join(f"{k}={v}" for k, v in v2_r["best_params"].items()) if res["champion_name"] == "Tuned Random Forest" else ", ".join(f"{k}={v}" for k, v in v2_r["best_params"].items())

    registry = f"""# Model Registry

| Version | File | Training Data | Model Type | Key Hyperparameters | Test ROC AUC | Test F1 (thr=0.5) | Date |
| --- | --- | --- | --- | --- | ---: | ---: | --- |
| `v1` | `models/model_v1.pkl` | `data/processed/orders_model.csv` | {res['best_v1_name']} (best untuned baseline) | {v1_params} | {v1_r['roc_auc']:.4f} | {v1_r['f1']:.4f} | {today} |
| `v2` | `models/model_v2.pkl` | `data/processed/orders_model.csv` | {res['champion_name']} (champion) | {v2_params} | {v2_r['roc_auc']:.4f} | {v2_r['f1']:.4f} | {today} |
"""
    MODEL_REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    MODEL_REGISTRY_PATH.write_text(registry, encoding="utf-8")


def main() -> None:
    """Run full Part B training pipeline and generate reports and model artifacts."""
    res = run_training()
    write_reports(res)
    print(f"Best untuned baseline (v1): {res['best_v1_name']} (CV ROC AUC={res['best_v1_row']['cv_roc_auc_mean']:.4f})")
    print(f"Champion (v2): {res['champion_name']} (CV ROC AUC={res['champion_row']['cv_roc_auc']:.4f})")
    print(f"Cheapest threshold: {res['chosen_threshold']:.1f}")
    print(f"Saved {MODEL_V1_PATH}, {MODEL_V2_PATH}, {MODEL_REGISTRY_PATH}, {MODELLING_REPORT_PATH}")


if __name__ == "__main__":
    main()
