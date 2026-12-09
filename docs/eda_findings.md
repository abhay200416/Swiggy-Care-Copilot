# Exploratory Data Analysis Findings (Part A)

All metrics below are computed via `compute_eda(read_orders("data/raw/orders.csv"))` on the raw dataset (`4,080` rows, `21` columns).

## (a) Five-Number Summaries and Skewness

| Column | Min | Q1 | Median | Q3 | Max | Skewness |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `order_value_inr` | 95.0 | 244.75 | 312.0 | 430.0 | 8874.0 | 12.3420 |
| `delivery_distance_km` | 0.4 | 2.40 | 3.7 | 5.4 | 14.0 | 1.0593 |
| `actual_delivery_min` | 13.0 | 39.00 | 49.0 | 59.0 | 290.0 | 2.6294 |
| `restaurant_rating` | 2.5 | 3.70 | 4.1 | 4.4 | 5.0 | -0.1385 |

**Most skewed column:** `order_value_inr` (`skewness = 12.3420`) is by far the most skewed because its lower bound is near 95 INR while its upper tail stretches to 8,874 INR (over 28× the median of 312 INR) due to log-normal high-AOV orders and 8 injected extreme values.

## (b) Outliers by the 1.5 × IQR Rule

Using `lower_fence = Q1 - 1.5 * IQR` and `upper_fence = Q3 + 1.5 * IQR`:

| Column | Q1 | Q3 | IQR | Lower Fence | Upper Fence | Below Lower | Above Upper | Total Outliers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `order_value_inr` | 244.75 | 430.0 | 185.25 | -33.125 | 707.875 | 0 | 421 | 421 |
| `delivery_distance_km` | 2.40 | 5.4 | 3.00 | -2.100 | 9.900 | 0 | 106 | 106 |
| `actual_delivery_min` | 39.00 | 59.0 | 20.00 | 9.000 | 89.000 | 0 | 108 | 108 |
| `restaurant_rating` | 3.70 | 4.4 | 0.70 | 2.650 | 5.450 | 13 | 0 | 13 |

- `order_value_inr` has the most IQR outliers (`421`, ~10.3% of raw rows) because the distribution is heavily right-skewed rather than symmetric.

## (c) Correlation of Numeric Columns with `refund_requested`

Sorted by absolute Pearson correlation (`|r|`):

| Feature | Correlation (`r`) | `|r|` |
| --- | ---: | ---: |
| `actual_delivery_min` | 0.3343 | 0.3343 |
| `restaurant_rating` | -0.1204 | 0.1204 |
| `order_hour` | 0.0769 | 0.0769 |
| `items_count` | 0.0512 | 0.0512 |
| `orders_last_90d` | -0.0337 | 0.0337 |
| `avg_order_value_inr` | 0.0334 | 0.0334 |
| `delivery_distance_km` | 0.0197 | 0.0197 |
| `promised_eta_min` | 0.0170 | 0.0170 |
| `customer_tenure_days` | -0.0154 | 0.0154 |
| `customer_age` | -0.0062 | 0.0062 |
| `order_value_inr` | 0.0004 | 0.0004 |

- `actual_delivery_min` has the strongest positive correlation with `refund_requested` (`r = 0.3343`), followed by `restaurant_rating` (`r = -0.1204`), showing that slower deliveries and lower-rated restaurants drive refund requests.

## (d) Refund Rate by Segment (`groupby` Aggregation)

### By `city_tier`

| `city_tier` | Orders | Refunds | Refund Rate (%) |
| --- | ---: | ---: | ---: |
| Metro | 3242 | 326 | 10.06% |
| Tier-2 | 838 | 110 | 13.13% |

Tier-2 orders have a ~3.07 percentage-point higher refund rate (`13.13%`) than Metro orders (`10.06%`).

### By `payment_mode`

| `payment_mode` | Orders | Refunds | Refund Rate (%) |
| --- | ---: | ---: | ---: |
| Card | 758 | 83 | 10.95% |
| Cash on Delivery | 696 | 84 | 12.07% |
| UPI | 2208 | 221 | 10.01% |
| Wallet | 418 | 48 | 11.48% |

Cash on Delivery (`12.07%`) and Wallet (`11.48%`) show slightly higher refund rates than Card (`10.95%`) and UPI (`10.01%`).

### By `weather`

| `weather` | Orders | Refunds | Refund Rate (%) |
| --- | ---: | ---: | ---: |
| Clear | 3299 | 323 | 9.79% |
| Rain | 781 | 113 | 14.47% |

Rainy weather increases the refund rate by ~4.68 percentage points (`14.47%` vs `9.79%` in clear weather).
