# Modelling Report (Part B)

## 1. Customer Segmentation (`src/segments.py`)

Customer table built on `customer_id` (`1,048` unique customers across `4,000` orders) using standardised `orders_last_90d`, `avg_order_value_inr`, and `customer_tenure_days` (`KMeans(random_state=42)`).

### K Evaluation (K = 2 to 6)

| K | Inertia | Silhouette Score |
| --- | --- | --- |
| 2 | 1473.63 | 0.5337 |
| 3 | 465.91 | 0.7000 |
| 4 | 362.45 | 0.5825 |
| 5 | 305.23 | 0.5777 |
| 6 | 260.35 | 0.4919 |

**Chosen K = 3:** Inertia drops sharply from `1473.63` at `K=2` to `465.91` at `K=3` (a 68.4% reduction) and flattens for `K >= 4`, forming a clear elbow. At the same time, the silhouette score peaks strongly at `0.7000` for `K=3` compared with `0.5337` (`K=2`) and `0.5825` (`K=4`), indicating well-separated, compact clusters.

### Segment Profiles

| Segment | Customers | Orders | Mean `orders_last_90d` | Mean `avg_order_value_inr` | Mean `customer_tenure_days` | Order Refund Rate (%) |
| --- | --- | --- | --- | --- | --- | --- |
| Frequent Loyal | 412 | 2605 | 14.00 | 278.58 | 704.57 | 9.90% |
| High-Value | 270 | 720 | 5.12 | 740.00 | 510.99 | 12.78% |
| New Occasional | 366 | 675 | 2.22 | 325.95 | 60.99 | 11.41% |

Artifacts saved: `data/processed/orders_model.csv`, `data/processed/customer_segments.csv`, and `models/segmenter.pkl`.

## 2. Train / Test Split (`src/train.py`)

Stratified 80/20 split on `refund_requested` (`random_state=42`) with `segment` one-hot encoded (`36` model features).

| Split | Total Rows | No Refund (0) | Refund (1) | Refund Rate (%) |
| --- | --- | --- | --- | --- |
| Train (80%) | 3200 | 2858 | 342 | 10.688% |
| Test (20%) | 800 | 715 | 85 | 10.625% |

## 3. Baselines and Metric Choice

- **Always-no-refund dummy accuracy (test set):** `0.8938` (`89.38%`).
- **Why accuracy is poor here:** Because only ~10.7% of orders request a refund, a trivial model that predicts zero refunds every time achieves 89.38% accuracy while missing 100% of actual refund cases. Under our asymmetric business cost (INR 120 per missed refund vs INR 15 per false alarm), ranking and recall-precision metrics (`ROC AUC`, `precision`, `recall`, `F1`) are essential rather than raw accuracy.

### Logistic Regression (Standardised, Train-Only Scaler) Test Confusion Matrix (Threshold = 0.5)

| Actual \ Predicted | Pred 0 (No Refund) | Pred 1 (Refund) |
| --- | --- | --- |
| Actual 0 (No Refund) | 713 | 2 |
| Actual 1 (Refund) | 67 | 18 |

- Precision: `0.9000` | Recall: `0.2118` | F1: `0.3429` | ROC AUC: `0.7901`

## 4. Model Comparison and 5-Fold Stratified Cross-Validation

| Model | Test Precision | Test Recall | Test F1 | Test ROC AUC | Train ROC AUC | 5-Fold CV ROC AUC (Mean ± Std) | Train - CV Gap |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.9000 | 0.2118 | 0.3429 | 0.7901 | 0.7867 | 0.7636 ± 0.0245 | 0.0230 |
| Random Forest | 0.9412 | 0.1882 | 0.3137 | 0.7470 | 1.0000 | 0.7365 ± 0.0209 | 0.2635 |
| XGBoost | 0.6296 | 0.2000 | 0.3036 | 0.6929 | 1.0000 | 0.7158 ± 0.0311 | 0.2842 |

- **Logistic Regression** shows virtually no overfitting (`gap = 0.0230`).
- **Random Forest** overfits substantially (`gap = 0.2635`, train ROC AUC `1.0000` vs CV `0.7365`), because unpruned trees memorize training noise.
- **XGBoost (untuned)** also overfits (`gap = 0.2842`, train ROC AUC `1.0000` vs CV `0.7158`), motivating depth/regularization tuning.

## 5. Hyperparameter Tuning (5-Fold Stratified CV on Train)

- **Scoring metric (`roc_auc`):** Chosen because `refund_requested` is imbalanced (~10.7% positive) and the operating decision threshold is selected separately for cost minimization, so threshold-independent ranking separation across all probabilities is the right objective.
- **GridSearchCV (Random Forest):** Evaluated `12` combinations; `best_params_ = {'max_depth': 6, 'min_samples_leaf': 8}`; 5-fold CV ROC AUC = `0.7661`.
- **RandomizedSearchCV (XGBoost):** Evaluated `12` combinations (`n_iter=12`, `random_state=42`); `best_params_ = {'subsample': 0.9, 'reg_lambda': 5.0, 'n_estimators': 200, 'min_child_weight': 3, 'max_depth': 4, 'learning_rate': 0.02, 'colsample_bytree': 0.7}`; 5-fold CV ROC AUC = `0.7637`.

| Tuned Model | Combinations Evaluated | 5-Fold CV ROC AUC | Test Precision | Test Recall | Test F1 | Test ROC AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Tuned Random Forest | 12 | 0.7661 | 1.0000 | 0.1765 | 0.3000 | 0.7786 |
| Tuned XGBoost | 12 | 0.7637 | 1.0000 | 0.2118 | 0.3495 | 0.7820 |

- **Champion selection:** **Tuned Random Forest** is selected strictly by highest 5-fold CV ROC AUC (`0.7661`), not by test metrics.

## 6. Cost-Based Decision Threshold (`RISK_THRESHOLD`)

Using `Total Cost = 15 * FP + 120 * FN` on `Tuned Random Forest` test probabilities:

| Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Total Cost (INR) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.2 | 670 | 45 | 52 | 33 | 0.4231 | 0.3882 | 0.4049 | 6915 |
| 0.3 | 709 | 6 | 63 | 22 | 0.7857 | 0.2588 | 0.3894 | 7650 |
| 0.4 | 713 | 2 | 67 | 18 | 0.9000 | 0.2118 | 0.3429 | 8070 |
| 0.5 | 715 | 0 | 70 | 15 | 1.0000 | 0.1765 | 0.3000 | 8400 |

- **Chosen `RISK_THRESHOLD`:** `0.2` (cheapest total test cost: `INR 6915`).
- *Limitation:* Choosing `RISK_THRESHOLD` using the test-set threshold-cost table leaks threshold selection into test evaluation; in production, a separate validation fold should select the threshold before touching the held-out test set.

## 7. Regularization and Feature Interpretation

- **L2 vs L1 Logistic Regression (`C=0.1`, train-only `StandardScaler`):**
  - L2 (`solver="lbfgs"`): `0` coefficients are exactly zero.
  - L1 (`solver="liblinear"` because `lbfgs` does not support L1 penalty): `24` coefficients are exactly zero.
  - Features zeroed out by L1 (24): `order_month`, `order_dayofweek`, `is_weekend`, `order_value_inr`, `delivery_distance_km`, `promised_eta_min`, `customer_age`, `customer_tenure_days`, `is_high_value_order`, `delay_ratio`, `value_per_item`, `membership_level_code`, `city_tier_Metro`, `city_tier_Tier-2`, `cuisine_category_North Indian`, `cuisine_category_South Indian`, `payment_mode_Card`, `payment_mode_Cash on Delivery`, `payment_mode_Wallet`, `weather_Clear`, `weather_Rain`, `segment_Frequent Loyal`, `segment_High-Value`, `segment_New Occasional`.
- **Untuned Random Forest Out-of-Bag Score:** `0.9044`.

### Top 10 Features (Untuned RF Impurity Importance vs Test Permutation Importance, `scoring="roc_auc"`)

| Feature | RF Impurity Importance | Test Permutation ROC AUC Mean | Test Permutation Std |
| --- | --- | --- | --- |
| `delay_min` | 0.1049 | 0.0308 | 0.0158 |
| `delay_ratio` | 0.1026 | 0.0443 | 0.0173 |
| `actual_delivery_min` | 0.0965 | 0.0066 | 0.0089 |
| `value_per_item` | 0.0582 | -0.0008 | 0.0077 |
| `delivery_distance_km` | 0.0550 | -0.0057 | 0.0111 |
| `order_value_inr` | 0.0543 | -0.0064 | 0.0088 |
| `avg_order_value_inr` | 0.0535 | 0.0086 | 0.0065 |
| `customer_tenure_days` | 0.0530 | 0.0014 | 0.0046 |
| `restaurant_rating` | 0.0521 | 0.0221 | 0.0104 |
| `promised_eta_min` | 0.0461 | 0.0014 | 0.0054 |

- **Business sense:** The top impurity features include delivery delay (`delay_min`, `delay_ratio`, `actual_delivery_min`), `restaurant_rating`, and `customer_tenure_days`, which directly match refund drivers (late deliveries and lower-rated restaurants trigger dissatisfaction, while longer-tenured customers refund less). However, impurity importance also gives high rank to continuous features such as `value_per_item`, `delivery_distance_km`, and `order_value_inr`.
- **Permutation signal check:** On held-out test `roc_auc`, features carrying virtually no real signal (`perm_roc_auc_mean <= 0.002`) among the top 10 are: `value_per_item`, `delivery_distance_km`, `order_value_inr`, `customer_tenure_days`, `promised_eta_min`.

## 8. Fairness Check (`city_tier` on Test Set at `RISK_THRESHOLD = 0.2`)

| Group | Test N | Positives | Predicted Risky Rate | Recall | Precision |
| --- | --- | --- | --- | --- | --- |
| Metro | 634 | 67 | 0.0836 | 0.3731 | 0.4717 |
| Tier-2 | 166 | 18 | 0.1506 | 0.4444 | 0.3200 |
| **Abs Gap (|Metro - Tier-2|)** | - | - | 0.0670 | 0.0713 | 0.1517 |

- **Interpretation (indicative only):** `Tier-2` has only `18` positive test orders, so rate estimates have wide variance. The demographic parity gap (`0.0670`) reflects higher actual delay and refund prevalence in Tier-2 (`13.1%` vs `10.1%`), and the recall/precision gaps (`0.0713` / `0.1517`) are modest and acceptable given the small `Tier-2` positive count; if unacceptable, a concrete mitigation would be fitting group-specific thresholds (or post-processing equalized-odds calibration) on a validation split so recall is equalized across `Metro` and `Tier-2`.
