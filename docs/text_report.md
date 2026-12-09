# Text Pipeline & Ticket Classification Report (Part C)

## 1. Text Cleaning and Normalization (`src/text.py`)

`clean_text(s)` runs in order: lowercase -> regex removal of URLs, order references (`order #ORD...`), user mentions (`@user`), and hashtags (`#tag`) -> removal of punctuation and digits -> whitespace word tokenisation. `preprocess(s)` filters English stop words (`sklearn.feature_extraction.text.ENGLISH_STOP_WORDS`) and applies **Snowball stemming** (`nltk.stem.SnowballStemmer("english")`).

### Five Sample Tickets (Original vs Cleaned)

| Ticket ID | Original Text | Cleaned Tokens (`clean_text`) |
| --- | --- | --- |
| T0261 | incomplete order delivered, the raita is absent https://help.example.com/t/6474 | incomplete order delivered the raita is absent |
| T0814 | kyc verification is stuck and I cannot continue @support #worstservice | kyc verification is stuck and i cannot continue |
| T0542 | how many more days will the refund take to reflect, also why is my dinner so delayed, please help order #ORD003456 | how many more days will the refund take to reflect also why is my dinner so delayed please help |
| T0545 | I was promised a refund but nothing has come back to my account, very disappointed!!! | i was promised a refund but nothing has come back to my account very disappointed |
| T0161 | GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT | got paneer instead of chicken wrong item delivered this is urgent |

### Stemming vs Lemmatization Comparison

| Corpus Word | Snowball Stemmer (Chosen) | Lemmatizer |
| --- | --- | --- |
| `delivered` | `deliv` | `deliver` |
| `vegetables` | `veget` | `vegetable` |
| `increasing` | `increas` | `increase` |

**Why stemming suits care-routing:** Stemming deterministically merges surface inflections (`deliver`/`delivered`/`delivery` -> `deliv`, `cancel`/`cancelled`/`cancellation` -> `cancel`) with zero POS-tagging or external dictionary overhead. For short, noisy care tickets, this fast root collapse maximizes keyword match coverage across training and live routing requests.

## 2. Bag of Words, TF-IDF, and Manual TF-IDF

| Representation | Vocabulary Size | Matrix Shape | Zero Cells (%) |
| --- | ---: | --- | ---: |
| Bag of Words (`CountVectorizer`) | 170 | `(900, 170)` | 96.13% |
| TF-IDF (`TfidfVectorizer`) | 170 | `(900, 170)` | 96.13% |

### Step-by-Step `tfidf_manual` Arithmetic

- **Selected ticket:** `T0545` (index `0`): `"I was promised a refund but nothing has come back to my account, very disappointed!!!"`
- **Preprocessed tokens (5 terms):** `['promis', 'refund', 'come', 'account', 'disappoint']`
- **Term:** `"refund"`
  - `count("refund")` = `1`, `total_terms` = `5` -> $\text{TF} = 1 / 5 = 0.200000$
  - `total_docs` = `900`, `docs_containing("refund")` = `129` -> $\text{IDF} = \ln(900 / 129) = 1.942582$
  - $\text{TF-IDF} = 0.200000 \times 1.942582 = 0.388516$ (`tfidf_manual` returns `0.3885` to 4 d.p.)

#### Top 5 Terms in `T0545` by `tfidf_manual`

| Rank | Preprocessed Term | Manual TF-IDF Score |
| --- | --- | --- |
| 1 | `come` | 0.7167 |
| 2 | `promis` | 0.5627 |
| 3 | `account` | 0.5225 |
| 4 | `disappoint` | 0.5079 |
| 5 | `refund` | 0.3885 |

## 3. Class Balance (`data/raw/tickets.csv`)

| Category | Ticket Count |
| --- | --- |
| app_or_account | 150 |
| food_quality | 150 |
| late_delivery | 150 |
| payment_failure | 150 |
| refund_status | 150 |
| wrong_or_missing_item | 150 |
| **Total** | 900 |

## 4. Classifier 1: TF-IDF + Logistic Regression

Stratified 80/20 split (`random_state=42`): `720` train (`120` per class), `180` test (`30` per class). `TfidfVectorizer` fitted on training tickets only; saved to `models/ticket_tfidf_v1.pkl`.

| Category | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| `app_or_account` | 0.9032 | 0.9333 | 0.9180 | 30 |
| `food_quality` | 1.0000 | 0.9333 | 0.9655 | 30 |
| `late_delivery` | 0.9355 | 0.9667 | 0.9508 | 30 |
| `payment_failure` | 0.9375 | 1.0000 | 0.9677 | 30 |
| `refund_status` | 1.0000 | 0.9000 | 0.9474 | 30 |
| `wrong_or_missing_item` | 0.9355 | 0.9667 | 0.9508 | 30 |
| **macro avg** | 0.9519 | 0.9500 | 0.9500 | 180 |

### Confusion Matrix (Test Set, Rows = True, Cols = Predicted)

| True \ Pred | app_or_account | food_quality | late_delivery | payment_failure | refund_status | wrong_or_missing_item |
| --- | --- | --- | --- | --- | --- | --- |
| app_or_account | 28 | 0 | 1 | 1 | 0 | 0 |
| food_quality | 1 | 28 | 0 | 0 | 0 | 1 |
| late_delivery | 1 | 0 | 29 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 30 | 0 | 0 |
| refund_status | 1 | 0 | 0 | 1 | 27 | 1 |
| wrong_or_missing_item | 0 | 0 | 1 | 0 | 0 | 29 |

## 5. Classifier 2: `all-MiniLM-L6-v2` Embeddings + PyTorch MLP

Lightly cleaned (not stemmed) tickets encoded into a `(900, 384)` matrix (`384` columns asserted in code). Architecture: `Linear(384, 128) -> ReLU -> Dropout(0.3) -> Linear(128, 64) -> ReLU -> Dropout(0.2) -> Linear(64, 6)` with `nn.CrossEntropyLoss` on raw logits, `Adam(lr=0.001, weight_decay=1e-4)`, `120` epochs using the 5-step training loop (`zero_grad` -> `forward` -> `loss` -> `backward` -> `step`). Regularization combines **Dropout** (`0.3` / `0.2`) and **L2 weight decay** (`1e-4`) to prevent co-adaptation and weight blow-up on 720 short training embeddings in 384 dimensions. Weights saved to `models/ticket_mlp_v1.pt`.

### Training Loss (Every 10 Epochs)

| Epoch | Training Cross-Entropy Loss |
| --- | --- |
| 10 | 1.7321 |
| 20 | 1.5819 |
| 30 | 1.2944 |
| 40 | 0.8990 |
| 50 | 0.5608 |
| 60 | 0.3504 |
| 70 | 0.2316 |
| 80 | 0.1605 |
| 90 | 0.1385 |
| 100 | 0.1201 |
| 110 | 0.0952 |
| 120 | 0.0832 |

### Test Evaluation (`model.eval()` + `torch.no_grad()`)

- Train macro-F1: `0.9889` | Test cross-entropy loss: `0.0676` | Test macro-F1: `0.9722`
- **Overfitting interpretation:** Training loss declines smoothly from `1.7321` at epoch 10 to `0.0832` at epoch 120, reaching a train macro-F1 of `0.9889` versus test macro-F1 `0.9722`. Because the gap between train and test macro-F1 is small (`0.0167`) and test loss remains low (`0.0676`), Dropout and weight decay effectively control overfitting.

| Category | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| `app_or_account` | 0.9667 | 0.9667 | 0.9667 | 30 |
| `food_quality` | 1.0000 | 0.9667 | 0.9831 | 30 |
| `late_delivery` | 1.0000 | 1.0000 | 1.0000 | 30 |
| `payment_failure` | 0.9677 | 1.0000 | 0.9836 | 30 |
| `refund_status` | 0.9333 | 0.9333 | 0.9333 | 30 |
| `wrong_or_missing_item` | 0.9667 | 0.9667 | 0.9667 | 30 |
| **macro avg** | 0.9724 | 0.9722 | 0.9722 | 180 |

### Confusion Matrix (Test Set, Rows = True, Cols = Predicted)

| True \ Pred | app_or_account | food_quality | late_delivery | payment_failure | refund_status | wrong_or_missing_item |
| --- | --- | --- | --- | --- | --- | --- |
| app_or_account | 29 | 0 | 0 | 1 | 0 | 0 |
| food_quality | 0 | 29 | 0 | 0 | 1 | 0 |
| late_delivery | 0 | 0 | 30 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 30 | 0 | 0 |
| refund_status | 1 | 0 | 0 | 0 | 28 | 1 |
| wrong_or_missing_item | 0 | 0 | 0 | 0 | 1 | 29 |

## 6. Model Comparison, Error Analysis, and Routing Selection

| Metric / Class F1 | Classifier 1: TF-IDF + LR | Classifier 2: MiniLM + PyTorch MLP |
| --- | --- | --- |
| `app_or_account` F1 | 0.9180 | 0.9667 |
| `food_quality` F1 | 0.9655 | 0.9831 |
| `late_delivery` F1 | 0.9508 | 1.0000 |
| `payment_failure` F1 | 0.9677 | 0.9836 |
| `refund_status` F1 | 0.9474 | 0.9333 |
| `wrong_or_missing_item` F1 | 0.9508 | 0.9667 |
| **Macro-F1** | 0.9500 | 0.9722 |

### Error Analysis (6 Distinct Misclassified Test Tickets)

| Classifier | Ticket ID | Ticket Text | True | Predicted | Likely Cause |
| --- | --- | --- | --- | --- | --- |
| MiniLM + PyTorch MLP | T0596 | Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!! | `refund_status` | `wrong_or_missing_item` | Multi-intent ticket: the primary `refund_status` complaint is followed by a distracting `also they packed the wrong item and forgot the extra side` clause, pulling the classifier toward `wrong_or_missing_item`. |
| MiniLM + PyTorch MLP | T0273 | the masala dosa I paid for is missing in the delivery, also I was promised a refund but nothing has come back to my account | `wrong_or_missing_item` | `refund_status` | Multi-intent ticket: the primary `wrong_or_missing_item` complaint is followed by a distracting `also i was promised a refund but nothing has come back to my account` clause, pulling the classifier toward `refund_status`. |
| MiniLM + PyTorch MLP | T0514 | cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice | `refund_status` | `app_or_account` | Multi-intent ticket: the primary `refund_status` complaint is followed by a distracting `also the app crashes every time i open the cart` clause, pulling the classifier toward `app_or_account`. |
| MiniLM + PyTorch MLP | T0646 | The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!! | `food_quality` | `refund_status` | Multi-intent ticket: the primary `food_quality` complaint is followed by a distracting `also i was promised a refund but nothing has come back to my account` clause, pulling the classifier toward `refund_status`. |
| MiniLM + PyTorch MLP | T0756 | unable to update my delivery address in the application, also the wallet payment did not go through yet money is gone order #ORD001761 | `app_or_account` | `payment_failure` | Multi-intent ticket: the primary `app_or_account` complaint is followed by a distracting `also the wallet payment did not go through yet money is gone order #ord001761` clause, pulling the classifier toward `payment_failure`. |
| TF-IDF + Logistic Regression | T0547 | refund shows processed but I have not received it in my bank, also transaction declined error but balance reduced, thanks | `refund_status` | `payment_failure` | Multi-intent ticket: the primary `refund_status` complaint is followed by a distracting `also transaction declined error but balance reduced` clause, pulling the classifier toward `payment_failure`. |

**Routing classifier chosen for Parts E and F:** Classifier 2 (`MiniLM + PyTorch MLP`) (Macro-F1: `0.9722` vs `0.9500`), implemented in `classify_ticket(text) -> (category, confidence)` in `src/text.py`. It achieves higher overall macro-F1 (`0.9722` vs `0.9500`), outperforms TF-IDF on 5 of 6 categories (including `1.0000` F1 on `late_delivery`), captures semantic phrasing beyond exact stemmed keywords, and reuses the cached `all-MiniLM-L6-v2` embedder already used in Parts D and E.
