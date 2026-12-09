# Swiggy-Care-Copilot

End-to-end customer care analytics, refund-risk modelling, ticket classification, policy-grounded RAG, tool-using agent, and FastAPI serving layer.

## Reproduction Commands

Run in order from the repository root (`uv sync` or `pip install -r requirements.txt`):

```powershell
# 0. Generate synthetic raw data (data/raw/orders.csv, tickets.csv, policies.md)
python src/generate_data.py

# 1. Part A: Audit, clean orders, and build unscaled features
python -m src.data
python -m src.features

# 2. Part B: Customer segmentation, model training/tuning, and inference check
python -m src.segments
python -m src.train
python -m src.predict

# 3. Part C: Text cleaning, TF-IDF + LR and MiniLM + PyTorch MLP ticket classifiers
python -m src.text

# 4. Part D: Policy chunking, vector store, retrieval evaluation, and mock LLM check
python -m src.rag
python -m src.llm

# 5. Part E: Tool-using Care Copilot agent, 12-turn memory session, and scenarios
python -m src.agent

# 6. Part F: Start the FastAPI server
uvicorn app:app --host 127.0.0.1 --port 8000
```

## Results summary

All metrics below match the generated reports in [docs/modelling_report.md](docs/modelling_report.md), [docs/text_report.md](docs/text_report.md), and [docs/rag_report.md](docs/rag_report.md).

| Component | Model / Method | Primary Metric(s) |
| --- | --- | --- |
| Part B (Champion, Refund Risk) | Tuned Random Forest (`max_depth=6`, `min_samples_leaf=8`, `n_estimators=200`) | 5-Fold CV ROC AUC: `0.7661` \| Test ROC AUC: `0.7786` \| Test F1 (`thr=0.5`): `0.3000` \| At `RISK_THRESHOLD=0.2`: Precision `0.4231`, Recall `0.3882`, F1 `0.4049`, Cost `INR 6,915` |
| Part C (Classifier 1, Ticket Triage) | TF-IDF + Logistic Regression | Test Macro-F1: `0.9500` |
| Part C (Classifier 2, Chosen Router) | `all-MiniLM-L6-v2` + PyTorch MLP | Test Macro-F1: `0.9722` |
| Part D (Policy RAG) | Section Chunker + `all-MiniLM-L6-v2` | Hit@1: `10/12 (83.33%)` \| Hit@3: `11/12 (91.67%)` \| Out-of-scope refused (`MIN_SCORE=0.25`): `3/3` |
| Part D (Policy RAG) | Fixed-Size (200 chars) + `all-MiniLM-L6-v2` | Hit@1: `10/12 (83.33%)` \| Hit@3: `11/12 (91.67%)` |
| Part D (Baseline) | Keyword Overlap (stop-word filtered) | Hit@1: `5/12 (41.67%)` \| Hit@3: `6/12 (50.00%)` |

## Model card

- **Intended use:** Proactive care outreach prioritization (`predict_refund_risk` / `/predict-risk`), automated support-ticket category routing (`classify_ticket` / `/triage`), and policy-grounded care assistance (`run_agent` / `/ask`). Not intended for automated refund denial without human review.
- **Data:** Entirely **synthetic** data generated deterministically by `src/generate_data.py` (`SEED=2604`): `4,080` raw orders (`4,000` unique after deduplication), `900` support tickets across 6 balanced categories (`150` each), and `12` policy sections (`P01`–`P12`).
- **Metrics:** Champion refund-risk model (`models/model_v2.pkl`) achieves `0.7661` 5-fold CV ROC AUC, `0.7786` test ROC AUC, and `0.4049` F1 at `RISK_THRESHOLD = 0.2`. Chosen ticket classifier (`models/ticket_mlp_v1.pt`) achieves `0.9722` test macro-F1.
- **Fairness findings (Part B):** Evaluated on the `800`-order test set at `RISK_THRESHOLD = 0.2` across `city_tier`: `Metro` (`n=634`, `67` positives) has predicted risky rate `0.0836`, recall `0.3731`, precision `0.4717`; `Tier-2` (`n=166`, `18` positives) has predicted risky rate `0.1506`, recall `0.4444`, precision `0.3200` (absolute gaps: `0.0670` demographic parity, `0.0713` recall, `0.1517` precision). Gaps are indicative only because `Tier-2` has only `18` positive test orders.
- **Known limitations:** Synthetic data distributions do not capture real regional noise or multi-language complaints; Part A cleaning medians/IQR fences and Part B K-Means centroids were fit across all `4,000` rows by design; `RISK_THRESHOLD = 0.2` was selected on the test-set cost table; `mock_llm` is deterministic and extractive rather than a live LLM; multi-intent tickets (`also ...`) are the main source of single-label routing errors.
- **Human-oversight rule:** Per Policy `P12`, every order flagged as high refund risk (`risk_probability >= 0.2`), every ticket routed with confidence `< 0.60`, and any ticket unresolved after `48` hours must be reviewed by a human care executive before any automatic rejection or denial.

## Monitoring and retraining

1. **Rolling refund rate (`refund_requested`):** Baseline is `10.68%`. Trigger data audit and model retraining if the 7-day rolling refund rate drifts outside `8.2%–13.2%` (`±2.5` percentage points) for 7 consecutive days.
2. **Delivery delay distribution (`delay_min`):** Baseline mean is `~14.4` min. Trigger retraining of `model_v2.pkl` and cost-threshold recalibration (on a validation split) if Population Stability Index (`PSI > 0.20`) or p95 delay shifts by `> 10` minutes over a 14-day window.
3. **Ticket category mix, confidence, and RAG refusal rate:** Baseline is balanced (`16.7%` per class). Trigger retraining of `ticket_mlp_v1.pt` if any category's weekly share shifts by `> 8` percentage points or low-confidence (`< 0.60`) predictions exceed `10%`; trigger re-chunking/re-embedding of `policy_store.json` if `MIN_SCORE = 0.25` refusal rate on in-scope care queries exceeds `15%` or whenever `data/raw/policies.md` is edited.

## Versioning

- **Track in Git:** Source code (`src/`, `app.py`), prompt templates (`prompts/system_prompt.md`), documentation and reports (`README.md`, `docs/`, `models/model_registry.md`), dependency manifests (`pyproject.toml`, `requirements.txt`, `uv.lock`, `.python-version`), and `.gitignore`.
- **Track in Data/Model Version Control (DVC or object storage):** Raw immutable datasets (`data/raw/orders.csv`, `data/raw/tickets.csv`), derived processed datasets (`data/processed/*`), and serialized binary artifacts (`models/segmenter.pkl`, `models/model_v1.pkl`, `models/model_v2.pkl`, `models/ticket_tfidf_v1.pkl`, `models/ticket_mlp_v1.pt`).
- **Why code alone cannot reproduce a trained model:** Trained weights, fitted scalers, K-Means centroids, and TF-IDF vocabularies depend on the exact training data snapshot, random state, and library versions; running identical code against a newer or modified `orders.csv` or `tickets.csv` changes imputation statistics, tree splits, and decision boundaries.

## Responsible AI checklist

1. **Data representativeness:** **Not met** — dataset is synthetic (`src/generate_data.py`) and does not reflect real production restaurant, weather, or multilingual customer distributions (`README.md` Model card).
2. **Missing data and outliers handled:** **Met** — `src/data.py` (`clean_orders`) and [docs/data_audit.md](docs/data_audit.md) Sections 2 and 4 document exact deduplication (`80` rows), median imputation (`restaurant_rating`, `customer_age`), and IQR outlier flagging (`is_high_value_order`).
3. **Bias evaluated on all groups:** **Met (partial)** — [docs/modelling_report.md](docs/modelling_report.md) Section 8 evaluates demographic parity, recall, and precision across `Metro` and `Tier-2` (`city_tier`); other attributes (`cuisine_category`, `customer_age`) were not subgroup-audited.
4. **Stability under cross-validation:** **Met** — [docs/modelling_report.md](docs/modelling_report.md) Sections 4 and 5 evaluate all models across 5-fold stratified CV (`mean ± std` ROC AUC) and select the champion by CV score.
5. **Explainability:** **Met** — [docs/modelling_report.md](docs/modelling_report.md) Section 7 provides L1/L2 sparsity, RF impurity importance, and test permutation ROC AUC importance; [docs/rag_report.md](docs/rag_report.md) and [docs/agent_report.md](docs/agent_report.md) provide `[Pxx]`/`[MEMORY]` citations and full `thought`/`action`/`action_input`/`observation` traces.
6. **Privacy:** **Met** — Dataset uses synthetic IDs (`C0001`, `ORD000001`) with zero real PII; session `Memory` (`src/memory.py`, `app.py`) stores conversational name/city only in volatile process memory.
7. **Human oversight for high-risk decisions:** **Met** — Policy `P12` ([data/raw/policies.md](data/raw/policies.md)) and the Model card mandate human review before rejecting any high-risk order (`>= 0.2`) or ticket unresolved after 48 hours.
8. **Continuous monitoring:** **Met (plan defined; live telemetry not deployed)** — Monitoring signals and concrete retraining triggers are defined in `README.md` (Monitoring and retraining); automated production alerting is outside this local repository's scope.
