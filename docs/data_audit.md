# Data Audit Report (Part A)

Audit executed via `audit_orders(read_orders("data/raw/orders.csv"))` on the raw dataset before cleaning.

## 1. Raw Dataset Overview

| Metric | Value |
| --- | --- |
| Raw shape | `(4080, 21)` (4,080 rows, 21 columns) |
| Fully duplicated rows | `80` |
| Duplicate `order_id` values | `80` |
| Total missing cells | `364` (`169` in `restaurant_rating`, `195` in `customer_age`) |

## 2. Schema, Data Types, and Missing Values

| Column | Data Type | Missing Count |
| --- | --- | ---: |
| `order_id` | `str` | 0 |
| `customer_id` | `str` | 0 |
| `order_date` | `str` | 0 |
| `order_hour` | `int64` | 0 |
| `city` | `str` | 0 |
| `city_tier` | `str` | 0 |
| `cuisine_category` | `str` | 0 |
| `membership_level` | `str` | 0 |
| `payment_mode` | `str` | 0 |
| `weather` | `str` | 0 |
| `items_count` | `int64` | 0 |
| `order_value_inr` | `int64` | 0 |
| `delivery_distance_km` | `float64` | 0 |
| `promised_eta_min` | `int64` | 0 |
| `actual_delivery_min` | `int64` | 0 |
| `restaurant_rating` | `float64` | 169 |
| `customer_age` | `float64` | 195 |
| `customer_tenure_days` | `int64` | 0 |
| `orders_last_90d` | `int64` | 0 |
| `avg_order_value_inr` | `int64` | 0 |
| `refund_requested` | `int64` | 0 |

## 3. Numeric Summary (`df.describe()`)

| Column | count | mean | std | min | 25% | 50% | 75% | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `order_hour` | 4080.0 | 17.2833 | 3.7804 | 10.0 | 14.00 | 18.0 | 20.0 | 23.0 |
| `items_count` | 4080.0 | 3.5892 | 1.5836 | 1.0 | 2.00 | 3.0 | 5.0 | 9.0 |
| `order_value_inr` | 4080.0 | 397.3439 | 370.3997 | 95.0 | 244.75 | 312.0 | 430.0 | 8874.0 |
| `delivery_distance_km` | 4080.0 | 4.1320 | 2.3687 | 0.4 | 2.40 | 3.7 | 5.4 | 14.0 |
| `promised_eta_min` | 4080.0 | 36.5123 | 9.9172 | 15.0 | 29.00 | 35.0 | 42.0 | 80.0 |
| `actual_delivery_min` | 4080.0 | 50.9583 | 18.8397 | 13.0 | 39.00 | 49.0 | 59.0 | 290.0 |
| `restaurant_rating` | 3911.0 | 4.0840 | 0.4919 | 2.5 | 3.70 | 4.1 | 4.4 | 5.0 |
| `customer_age` | 3885.0 | 40.7977 | 13.8887 | 18.0 | 28.00 | 41.0 | 53.0 | 65.0 |
| `customer_tenure_days` | 4080.0 | 557.5735 | 293.4215 | 3.0 | 417.75 | 588.0 | 755.0 | 1309.0 |
| `orders_last_90d` | 4080.0 | 10.9130 | 5.7751 | 1.0 | 5.00 | 13.0 | 15.0 | 22.0 |
| `avg_order_value_inr` | 4080.0 | 370.7203 | 184.1743 | 156.0 | 262.00 | 298.5 | 355.0 | 963.0 |
| `refund_requested` | 4080.0 | 0.1069 | 0.3090 | 0.0 | 0.00 | 0.0 | 0.0 | 1.0 |

## 4. Cleaning Choices (`src/data.py` -> `clean_orders`)

1. **Duplicate removal**: Exact duplicate rows (`80` rows) are dropped with `keep="first"`, leaving `4,000` rows with unique `order_id` values.
2. **Date parsing**: `order_date` is parsed with explicit format `format="%d-%m-%Y"` to prevent ambiguous day/month swaps.
3. **Missing value imputation**:
   - `restaurant_rating` (`165` missing after deduplication): imputed with the **median (`4.1`)**. Ratings are bounded in `[2.5, 5.0]` on a 0.1-step scale with slight left skew (`-0.1368`), so the median stays on the valid 0.1-point grid and resists low-rating outliers better than the mean (`4.0841`).
   - `customer_age` (`189` missing after deduplication): imputed with the **median (`41.0`)**. Ages span `[18, 65]` as whole years, so the median yields an integer age at the center of the distribution (`mean = 40.8670`, `skew = -0.0094`) without introducing fractional ages or sensitivity to tail skew.
4. **Outlier handling (`is_high_value_order`)**: On the 4,000 deduplicated rows, `order_value_inr` has `Q1 = 245.0`, `Q3 = 429.0`, `IQR = 184.0`, giving a lower fence of `-31.0` and an upper fence of `705.0`. This flags `410` orders (`10.25%`) as `is_high_value_order = True` rather than deleting them. Deleting these rows would be **wrong** because most of the flagged orders are legitimate high-AOV orders from a real customer segment (not data errors, alongside only 8 injected extreme values >= 4,500 INR), so dropping ~10% of records would distort revenue distributions, bias customer behavior, and break downstream `order_id` joins with support tickets.

Output saved to `data/processed/orders_clean.csv` with shape `(4000, 22)`, zero missing values, and unique `order_id`.

## 5. Feature Engineering Choices (`src/features.py` -> `build_features`)

1. **Distance binning (`distance_band`)**: `delivery_distance_km` spans `0.4` to `14.0` km. Manual bin edges `[0.0, 2.0, 5.0, 8.0, 15.0]` with `include_lowest=True` and labels `["0-2km", "2-5km", "5-8km", "8-15km"]` cover the entire range so every row lands in a valid band (`0` missing values; counts: `0-2km`: 758, `2-5km`: 2,065, `5-8km`: 898, `8-15km`: 279).
2. **Ordinal encoding (`membership_level_code`)**: Uses the explicit mapping `{"Basic": 0, "Silver": 1, "Gold": 2}` to preserve `Basic < Silver < Gold`. An alphabetical integer encoding (`Basic -> 0, Gold -> 1, Silver -> 2`) would be wrong because it places `Gold` between `Basic` and `Silver`, inverting the top two loyalty tiers. Linear models, distance calculations, and numeric tree splits would then treat `Silver` as outranking `Gold`, corrupting both ordinal ordering and step differences.
3. **Deferred feature scaling**: Numeric features are left unscaled in `data/processed/orders_features.csv` and scaled only inside the modelling pipeline (Part B) after the train/test split. Fitting a scaler before splitting would leak test-set mean and variance into training features, making evaluation metrics overly optimistic; deferring scaling keeps the held-out test set honest. *(Known simplification: by design in Parts A and B, the cleaning imputation medians, IQR outlier fences, and segmentation statistics are computed across all 4,000 rows rather than inside a train-only fit.)*
