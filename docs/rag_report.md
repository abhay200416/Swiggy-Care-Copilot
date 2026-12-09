# RAG & Policy Grounding Report (Part D)

## 1. Chunking Comparison (`src/rag.py`)

| Chunker | Chunk Count | Unit / Boundary |
| --- | ---: | --- |
| Section Chunker (`P01`–`P12`) | 12 | One complete policy section (`## Pxx ...`) per chunk |
| Fixed-Size Chunker (200 chars) | 15 | Sliding 200-character slices (`F01`–`F15`) across `data/raw/policies.md` |

### Three Mid-Word / Mid-Sentence Fixed-Size Chunks

1. **`F02`** (`chars 200–400`): ends with `"...Approved refunds go back to the original paym"` (splits `"payment"` mid-word across `F02`/`F03`).
2. **`F05`** (`chars 800–1000`): begins with `", whichever the customer prefers."` (detached from `P03`) and ends with `"...Verified complaints receive a ref"` (splits `"refund"` mid-word across `F05`/`F06`).
3. **`F10`** (`chars 1800–2000`): begins with `"ked up it cannot be cancelled."` (splits `"picked"` mid-word from `F09`) and ends with `"Discounts are not co"` (splits `"combinable"` mid-word across `F10`/`F11`).

**Effect on meaning:** Cutting at a rigid 200-character boundary breaks domain keywords (`payment`, `refund`, `combinable`) into unrecognizable sub-strings and separates policy titles, conditions, and remedies across adjacent chunks, causing embeddings to lose context or retrieve partial rules without their subject.

## 2. Embeddings and Cosine Similarity Verification

- Both chunk sets are embedded with `all-MiniLM-L6-v2` (`384` columns asserted in code).
- Section chunks and their 384-d vectors are persisted as a plain JSON store at `data/processed/policy_store.json`.
- Manual `cosine_sim(a, b)` verified against `sklearn.metrics.pairwise.cosine_similarity` across all `66` distinct pairs of the 12 policy vectors (`>= 20` pairs required); **largest absolute difference = `4.44e-16`** (`< 1e-6`).

## 3. Retrieval Evaluation (12 In-Scope Questions)

| Method | Hit@1 | Hit@3 |
| --- | --- | --- |
| Section Chunker + MiniLM | 10 / 12 (83.33%) | 11 / 12 (91.67%) |
| Fixed-Size (200 chars) + MiniLM | 10 / 12 (83.33%) | 11 / 12 (91.67%) |
| Keyword Overlap Baseline | 5 / 12 (41.67%) | 6 / 12 (50.00%) |

### Per-Question Top-1 Comparison

| # | Question | Expected | Section Top-1 (Score) | Fixed-200 Top-1 (Score) | Keyword Top-1 (Overlap) |
| ---: | --- | :---: | --- | --- | --- |
| 1 | My food reached after an hour, do I get anything for the wait? | `P01` | `P04` (0.4460) | `F05` [`P03`/`P04`] (0.4105) | `P04` (2) |
| 2 | How long until the money is back in my bank account after cancelling? | `P02` | `P02` (0.5340) | `F03` [`P02`] (0.4818) | `P05` (1) |
| 3 | They forgot to include my raita | `P03` | `P03` (0.3080) | `F04` [`P02`/`P03`] (0.2740) | `NONE` (0) |
| 4 | The biryani was stone cold and soggy when it arrived | `P04` | `P04` (0.2763) | `F05` [`P03`/`P04`] (0.2488) | `P04` (1) |
| 5 | Amount debited from my UPI but the order did not go through | `P05` | `P05` (0.5190) | `F06` [`P04`/`P05`] (0.4708) | `P02` (2) |
| 6 | Can I pay by cash for a 3000 rupee order? | `P06` | `P06` (0.5507) | `F08` [`P06`/`P07`] (0.4994) | `P01` (1) |
| 7 | I changed my mind right after placing the order, any charge? | `P07` | `P07` (0.4088) | `F09` [`P07`] (0.4781) | `P07` (3) |
| 8 | Can I use two coupons together? | `P08` | `P08` (0.4246) | `F10` [`P07`/`P08`] (0.3796) | `NONE` (0) |
| 9 | I got a new SIM and need to update my registered number | `P09` | `P09` (0.4905) | `F11` [`P08`/`P09`] (0.3646) | `P09` (2) |
| 10 | The app freezes whenever I open the cart | `P10` | `P10` (0.5306) | `F13` [`P10`/`P11`] (0.4110) | `P10` (1) |
| 11 | Do Gold members pay delivery fee on small orders? | `P11` | `P11` (0.6623) | `F08` [`P06`/`P07`] (0.4840) | `P11` (4) |
| 12 | Nobody solved my issue for three days, who do I talk to? | `P12` | `P03` (0.3322) | `F15` [`P12`] (0.3044) | `P02` (1) |

### Failure Analysis

- **Keyword fails, semantic succeeds (vocabulary gaps):**
  - **Q02:** `bank account` / `cancelling` vs `original payment method` / `business days` (synonym mismatch).
  - **Q03:** `forgot` / `raita` vs `missing or incorrect item` (zero shared content words).
  - **Q05:** `debited` / `did not go through` vs `deducted` / `not confirmed` (synonym gap).
  - **Q06:** `cash` / `3000 rupee` vs `Cash on Delivery` / `2000 INR` (numeric and phrasing mismatch).
  - **Q08:** `two coupons` vs `one promo code` (lexicon mismatch).
- **Semantic retrieval misses:**
  - **Q01 (`P04` instead of `P01` at top-1; `P01` is rank 2):** Both `P01` and `P04` discuss food delivery and 1-hour / 60-minute timeframes; `"food reached after an hour"` matches `P04`'s `"food ... within 1 hour of delivery"` slightly more strongly than `P01`'s `"arrives 60 minutes ... promised ETA"`.
  - **Q12 (`P03` instead of `P12` in section chunks; fixed-200 `F15` hits `P12`):** `"three days"` and `"who do I talk to"` lack literal overlap with `P12`'s `"48 hours"`, `"unresolved"`, and `"senior care executive"`, whereas `F15` isolates just the escalation sentence without `P12`'s second sentence on high refund risk.
  - **Q11 (Fixed-200 `F08` instead of `P11`):** Splitting `P11` across `F13`/`F14` broke `"free delivery"` across the 200-char boundary (`"delive" | "ry"`), weakening its chunk match against `"delivery fee"`.

## 4. Hallucination Check (`MIN_SCORE = 0.25`)

- **Chosen `MIN_SCORE = 0.25`:** Across the 15 queries below, the highest out-of-scope score is `0.1381` while the lowest in-scope top-1 score is `0.2763`, leaving a clean margin `[0.14, 0.27]` where `0.25` separates every out-of-scope query from all 12 in-scope queries.
- **Results at `MIN_SCORE = 0.25`:**
  - **In-scope (`12` queries):** `0` of `12` are wrongly refused by `MIN_SCORE`; `10` of `12` return the exact expected policy citation (`Q01` returns `[P04]` and `Q12` returns `[P03]` due to top-1 retrieval misses).
  - **Out-of-scope (`3` queries):** `3` of `3` are refused with the exact string `No policy found for this question.`

| Type | Query | Top-1 ID | Top-1 Score | `answer()` Citation / Result |
| --- | --- | :---: | ---: | --- |
| In-scope Q01 | My food reached after an hour, do I get anything for the wait? | `P04` | 0.4460 | `[P04]` (expected `P01`) |
| In-scope Q02 | How long until the money is back in my bank account after cancelling? | `P02` | 0.5340 | `[P02]` |
| In-scope Q03 | They forgot to include my raita | `P03` | 0.3080 | `[P03]` |
| In-scope Q04 | The biryani was stone cold and soggy when it arrived | `P04` | 0.2763 | `[P04]` |
| In-scope Q05 | Amount debited from my UPI but the order did not go through | `P05` | 0.5190 | `[P05]` |
| In-scope Q06 | Can I pay by cash for a 3000 rupee order? | `P06` | 0.5507 | `[P06]` |
| In-scope Q07 | I changed my mind right after placing the order, any charge? | `P07` | 0.4088 | `[P07]` |
| In-scope Q08 | Can I use two coupons together? | `P08` | 0.4246 | `[P08]` |
| In-scope Q09 | I got a new SIM and need to update my registered number | `P09` | 0.4905 | `[P09]` |
| In-scope Q10 | The app freezes whenever I open the cart | `P10` | 0.5306 | `[P10]` |
| In-scope Q11 | Do Gold members pay delivery fee on small orders? | `P11` | 0.6623 | `[P11]` |
| In-scope Q12 | Nobody solved my issue for three days, who do I talk to? | `P03` | 0.3322 | `[P03]` (expected `P12`) |
| Out-of-scope 1 | What is the capital of Australia? | `P11` | 0.0207 | `No policy found for this question.` |
| Out-of-scope 2 | Recommend a good laptop under 60000 rupees | `P10` | 0.1381 | `No policy found for this question.` |
| Out-of-scope 3 | How do I invest in mutual funds? | `P02` | 0.0462 | `No policy found for this question.` |

## 5. RAG versus Fine-Tuning

Care policies change frequently—for example, updating the P01 late-delivery thresholds from 30 and 60 minutes to 25 and 45 minutes or revising wallet credit amounts.
With retrieval (RAG), editing `data/raw/policies.md` and rebuilding the 12-entry vector store takes seconds and immediately reflects the new numbers with verifiable `[Pxx]` citations.
Fine-tuning a model to memorize handbook rules would require collecting training pairs, re-running optimization on every policy edit, and risking stale or hallucinated thresholds that blend old and new rules.
Retrieval also lets `MIN_SCORE` refuse out-of-scope questions cleanly instead of extrapolating parametric memory.
By contrast, **predicting order refund risk (`refund_requested` in Part B)** and **routing noisy multi-intent support tickets (Part C)** are better solved by trained supervised models than by retrieval.
Those tasks require learning statistical weights and non-linear feature interactions across thousands of labelled orders (`delay_min`, `restaurant_rating`, `customer_tenure_days`) or dense embeddings, which static document lookup cannot compute.
