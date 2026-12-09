# API Request Log & Batch vs Real-Time Benchmarks (Part F)

## 1. Server Start Command

```powershell
uvicorn app:app --host 127.0.0.1 --port 8000
```

Health check (`GET /health` -> HTTP `200`, `187.19 ms`):

```json
{
  "status": "ok",
  "model_version": "v2",
  "risk_threshold": 0.2
}
```

## 2. Live POST Request & Response Logs

### `POST /predict-risk`

#### Request 1: Valid high-risk order (`ORD000266`) — HTTP `200` (`136.82 ms`)

Request JSON:
```json
{
  "order_id": "ORD000266",
  "customer_id": "C0861",
  "order_date": "2026-05-08",
  "order_hour": 22,
  "city": "Bengaluru",
  "city_tier": "Metro",
  "cuisine_category": "North Indian",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 2,
  "order_value_inr": 406,
  "delivery_distance_km": 2.5,
  "promised_eta_min": 30,
  "actual_delivery_min": 134,
  "restaurant_rating": 3.7,
  "customer_age": 35.0,
  "customer_tenure_days": 899,
  "orders_last_90d": 15,
  "avg_order_value_inr": 338,
  "is_high_value_order": false
}
```

Response JSON:
```json
{
  "order_id": "ORD000266",
  "risk_probability": 0.7791,
  "risk_threshold": 0.2,
  "is_high_risk": true
}
```

#### Request 2: Valid low-risk order (`ORD000002`) — HTTP `200` (`57.34 ms`)

Request JSON:
```json
{
  "order_id": "ORD000002",
  "customer_id": "C0973",
  "order_date": "2026-06-02",
  "order_hour": 16,
  "city": "Hyderabad",
  "city_tier": "Metro",
  "cuisine_category": "Fast Food",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Rain",
  "items_count": 6,
  "order_value_inr": 688,
  "delivery_distance_km": 3.5,
  "promised_eta_min": 29,
  "actual_delivery_min": 37,
  "restaurant_rating": 3.2,
  "customer_age": 26.0,
  "customer_tenure_days": 347,
  "orders_last_90d": 8,
  "avg_order_value_inr": 811,
  "is_high_value_order": false
}
```

Response JSON:
```json
{
  "order_id": "ORD000002",
  "risk_probability": 0.0941,
  "risk_threshold": 0.2,
  "is_high_risk": false
}
```

#### Request 3: Invalid payload (negative value + bad membership tier) — HTTP `422` (`18.39 ms`)

Request JSON:
```json
{
  "order_id": "ORD000266",
  "customer_id": "C0861",
  "order_date": "2026-05-08",
  "order_hour": 22,
  "city": "Bengaluru",
  "city_tier": "Metro",
  "cuisine_category": "North Indian",
  "membership_level": "Platinum",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 2,
  "order_value_inr": -150,
  "delivery_distance_km": 2.5,
  "promised_eta_min": 30,
  "actual_delivery_min": 134,
  "restaurant_rating": 3.7,
  "customer_age": 35.0,
  "customer_tenure_days": 899,
  "orders_last_90d": 15,
  "avg_order_value_inr": 338,
  "is_high_value_order": false
}
```

Response JSON:
```json
{
  "detail": [
    {
      "type": "literal_error",
      "loc": [
        "body",
        "membership_level"
      ],
      "msg": "Input should be 'Basic', 'Silver' or 'Gold'",
      "input": "Platinum",
      "ctx": {
        "expected": "'Basic', 'Silver' or 'Gold'"
      }
    },
    {
      "type": "greater_than",
      "loc": [
        "body",
        "order_value_inr"
      ],
      "msg": "Input should be greater than 0",
      "input": -150,
      "ctx": {
        "gt": 0.0
      }
    }
  ]
}
```

### `POST /triage`

#### Request 1: Valid late-delivery ticket — HTTP `200` (`2157.83 ms`)

Request JSON:
```json
{
  "ticket_text": "My order is 45 minutes late and rider is stuck"
}
```

Response JSON:
```json
{
  "category": "late_delivery",
  "confidence": 0.9976
}
```

#### Request 2: Valid payment-failure ticket — HTTP `200` (`22.69 ms`)

Request JSON:
```json
{
  "ticket_text": "Money debited via UPI twice but order failed"
}
```

Response JSON:
```json
{
  "category": "payment_failure",
  "confidence": 0.9928
}
```

#### Request 3: Invalid blank ticket (`ticket_text` whitespace) — HTTP `422` (`5.16 ms`)

Request JSON:
```json
{
  "ticket_text": "   "
}
```

Response JSON:
```json
{
  "detail": [
    {
      "type": "value_error",
      "loc": [
        "body",
        "ticket_text"
      ],
      "msg": "Value error, ticket_text must not be blank.",
      "input": "   ",
      "ctx": {
        "error": {}
      }
    }
  ]
}
```

### `POST /ask`

#### Request 1: Valid order + compensation query — HTTP `200` (`161.35 ms`)

Request JSON:
```json
{
  "message": "ORD000266 was delivered very late, what do I get?",
  "session_id": "demo-s1"
}
```

Response JSON:
```json
{
  "session_id": "demo-s1",
  "answer": "Order ORD000266 (Bengaluru, UPI, Gold member, INR 406) had promised ETA 30 min and actual delivery 134 min (delay 104 minutes). Under policy P01, compensation is INR 100. Refund risk is 0.7791 (high risk: True). [P01]",
  "trace": [
    {
      "thought": "Found valid order ID ORD000266 (message); validate existence via get_order_details first.",
      "action": "get_order_details",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "delay_min": 104,
        "order_value_inr": 406,
        "membership_level": "Gold"
      }
    },
    {
      "thought": "Order exists; evaluate P01 delay compensation via check_delay_compensation.",
      "action": "check_delay_compensation",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "delay_min": 104,
        "compensation_inr": 100,
        "policy_id": "P01"
      }
    },
    {
      "thought": "Estimate refund risk probability using Part B champion model.",
      "action": "predict_refund_risk",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "risk_probability": 0.7791,
        "threshold": 0.2,
        "is_high_risk": true
      }
    }
  ]
}
```

#### Request 2: Valid policy query — HTTP `200` (`104.57 ms`)

Request JSON:
```json
{
  "message": "How long does a card refund take?",
  "session_id": "demo-s1"
}
```

Response JSON:
```json
{
  "session_id": "demo-s1",
  "answer": "Refund Timelines Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]",
  "trace": [
    {
      "thought": "No order ID in message (classified as refund_status, conf=0.98); retrieve relevant care policies via search_policy.",
      "action": "search_policy",
      "action_input": {
        "query": "How long does a card refund take?"
      },
      "observation": [
        {
          "chunk_id": "P02",
          "score": 0.7222
        },
        {
          "chunk_id": "P01",
          "score": 0.379
        },
        {
          "chunk_id": "P05",
          "score": 0.3724
        }
      ]
    }
  ]
}
```

#### Request 3: Invalid blank message (`message` empty) — HTTP `422` (`2.68 ms`)

Request JSON:
```json
{
  "message": "",
  "session_id": "demo-s1"
}
```

Response JSON:
```json
{
  "detail": [
    {
      "type": "string_too_short",
      "loc": [
        "body",
        "message"
      ],
      "msg": "String should have at least 1 character",
      "input": "",
      "ctx": {
        "min_length": 1
      }
    }
  ]
}
```


## 3. Batch vs Real-Time Latency Benchmark (`src/predict.py`)

Measured on `4,000` cleaned orders (`data/processed/orders_clean.csv`) with `models/model_v2.pkl`:

| Mode | Scope | Total Time (ms) | Average / Per-Order Time (ms) | Agreement Check (20 Orders) |
| --- | --- | ---: | ---: | --- |
| `predict_one` (real-time) | 100 single-order calls | 4546.95 | 45.470 | Baseline |
| `predict_batch` (batch) | 1 call over 4,000 orders | 148.51 | 0.0371 | Max diff `2.78e-17` (in-memory `<= 1e-9`), `2.78e-17` (CSV `<= 1e-6`) |

`predict_batch` is **~1224.7× faster per order** than calling `predict_one` in a loop because pandas/scikit-learn vectorize feature engineering and tree scoring across all 4,000 rows in one pass rather than building 1-row DataFrames 4,000 times.
Use **`predict_one`** (via `/predict-risk` and the agent's `predict_refund_risk` tool) for live single-order chat messages and real-time checkout/delivery monitoring where an immediate ~45 ms single-order score is required.
Use **`predict_batch`** for offline nightly jobs that score thousands of delivered or delayed orders in bulk to generate proactive care-outreach queues and high-risk human-review lists.
