# Care Copilot Agent Report (Part E)

## 1. Decision Rule Table (`src/agent.py`)

Every `run_agent(message, session)` call executes **Perceive -> Reason -> Act -> Observe** and appends trace entries with exact keys `thought`, `action`, `action_input`, and `observation`.

| Rule | Condition (Perceive / Memory) | Tools / Action | Context Tag Order |
| --- | --- | --- | --- |
| 1. Invalid input | Empty/whitespace message OR malformed `ORD...` token | No tool called (`action='none'`); polite refusal | N/A |
| 2a. Key-facts query | Asks `remind me`, `what is my name`, `which order` | Read `Memory.facts` via `.get()` (`memory_key_facts`) | `[MEMORY]` first |
| 2b. Past-turn recall | Asks `what did i ask`, `earlier`, `previously` | `Memory.recall(message, k=2)` (`memory_vector_recall`) | `[MEMORY]` first |
| 3. Intro only | Greeting (`Hi`/`Hello`) with no question mark or order ID | Update `Memory.facts`; no tool called | `[MEMORY]` first |
| 4. Valid / remembered order ID | Well-formed `ORD\d{6}` in message, OR remembered `last_order_id` for lateness/compensation | `get_order_details` -> if found: `check_delay_compensation`, `predict_refund_risk` (stop on error) | `[P01]` summary first, `[MEMORY]` second |
| 5. Policy question | No order ID and not a memory query (uses `classify_ticket` + `MIN_SCORE=0.25`) | `search_policy(message)` | Retrieved `[Pxx]` chunks first, `[MEMORY]` second |

## 2. Input Validation & Refusal Behaviour

| Case | Input | Tools Called | Trace (`thought` / `action` / `action_input` / `observation`) | Response |
| --- | --- | --- | --- | --- |
| Empty / whitespace | `'   '` | none (0 calls) | {'thought': 'Message is empty or whitespace-only; refuse politely without calling any tool.', 'action': 'none', 'action_input': {'reason': 'empty_message'}, 'observation': 'Your message is empty. Please share your question or order ID (for example, ORD000266) so I can help.'} | Your message is empty. Please share your question or order ID (for example, ORD000266) so I can help. |
| Malformed order ID | `Where is ORD00026?` | none (0 calls) | {'thought': "Detected malformed order ID 'ORD00026' (must be ORD + 6 digits); refuse politely with no tool calls.", 'action': 'none', 'action_input': {'malformed_order_id': 'ORD00026'}, 'observation': "Order ID 'ORD00026' is malformed. Please provide an order ID starting with 'ORD' followed by exactly six digits (for example, ORD000266)."} | Order ID 'ORD00026' is malformed. Please provide an order ID starting with 'ORD' followed by exactly six digits (for example, ORD000266). |
| Unknown valid order ID | `ORD999999 never reached me` | `get_order_details` (1 call only) | {'thought': 'Found valid order ID ORD999999 (message); validate existence via get_order_details first. Order not found; stopping without calling other tools.', 'action': 'get_order_details', 'action_input': {'order_id': 'ORD999999'}, 'observation': {'error': 'Order ID ORD999999 was not found.'}} | I could not find order ORD999999 in our records. Please verify your order ID and try again. |

## 3. Scripted 12-Turn Session Transcript (`MAX_CONTEXT_TOKENS = 150`)

- **Context-window guard:** `history_for_prompt()` keeps only the most recent turns whose whitespace-separated word count stays within `150` tokens (`view_tokens <= 150` on all 12 turns), dropping older turns starting at Turn 4 without deleting `Memory.facts` or `Memory.vector_entries`.
- **Memory sourcing:** Turn 3 resolves `"it"` to `ORD000266` using `Memory.facts["last_order_id"]`; Turn 11 answers `Aarav` and `ORD000266` from `Memory.facts` after early turns have left the buffer view; Turn 12 answers using `Memory.recall()` matching Turn 6 (`similarity = 0.5552`).

| Turn | User Text | Answer | Tools Called | Buffer Tokens (View / Total) | Older Dropped? | Recalled Turns | Memory Component Note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Hi, I am Aarav from Pune. | Hello Aarav from Pune! I have noted your details and can help with order delays, refund risk, or care policies. [MEMORY] | none | 27 (total 27) | No | none | - |
| 2 | My order ORD000266 was very late. | Order ORD000266 (Bengaluru, UPI, Gold member, INR 406) had promised ETA 30 min and actual delivery 134 min (delay 104 minutes). Under policy P01, compensation is INR 100. Refund risk is 0.7791 (high risk: True). [P01] | get_order_details, check_delay_compensation, predict_refund_risk | 69 (total 69) | No | T1 (0.1524) | - |
| 3 | Will I get any compensation for it? | Order ORD000266 (Bengaluru, UPI, Gold member, INR 406) had promised ETA 30 min and actual delivery 134 min (delay 104 minutes). Under policy P01, compensation is INR 100. Refund risk is 0.7791 (high risk: True). [P01] | get_order_details, check_delay_compensation, predict_refund_risk | 112 (total 112) | No | T2 (0.1132), T1 (0.0451) | Supplied by **key facts** (`last_order_id=ORD000266`) |
| 4 | Also what is the refund timeline for UPI? | Refund Timelines Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] | search_policy | 140 (total 167) | Yes | T2 (0.2707), T3 (0.2178) | - |
| 5 | Can I use two promo codes next time? | Promo Codes and Discounts Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08] | search_policy | 137 (total 206) | Yes | T2 (0.2399), T3 (0.1533) | - |
| 6 | How do I change my registered mobile number? | Account and Mobile Number Changes The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09] | search_policy | 141 (total 253) | Yes | T5 (0.2203), T2 (0.1347) | - |
| 7 | Do Gold members get free delivery? | Gold Membership Benefits Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11] | search_policy | 127 (total 294) | Yes | T2 (0.1921), T3 (0.1879) | - |
| 8 | The app freezes on the cart page. | App Problems For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10] | search_policy | 131 (total 337) | Yes | T2 (0.1882), T7 (0.1296) | - |
| 9 | What is the cancellation fee after the restaurant accepts? | Order Cancellation An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07] | search_policy | 138 (total 391) | Yes | T4 (0.3241), T7 (0.3065) | - |
| 10 | Is Cash on Delivery allowed for a 2500 rupee order? | Cash on Delivery Rules Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06] | search_policy | 142 (total 436) | Yes | T7 (0.4200), T9 (0.2303) | - |
| 11 | Remind me which order I complained about and what is my name? | Customer name is Aarav from Pune; last complained order ID is ORD000266. [MEMORY] | none | 124 (total 461) | Yes | T2 (0.4922), T3 (0.1880) | Supplied by **key facts** (`name=Aarav`, `last_order_id=ORD000266`) after buffer dropped older turns |
| 12 | What did I ask earlier about changing my number? | In turn 6 (similarity 0.5552), you asked: 'How do I change my registered mobile number?'. [MEMORY] | none | 149 (total 486) | Yes | T6 (0.5552), T11 (0.3059) | Supplied by **vector memory** recalling **Turn 6** (`sim=0.5552`) |

## 4. Eight-Scenario Single-Message Evaluation

| # | Message | Tools Called | Delay & Compensation | Expected | Matches? |
| --- | --- | --- | --- | --- | --- |
| 1 | ORD000266 was delivered so late, what do I get? | get_order_details, check_delay_compensation, predict_refund_risk | delay 104 min, INR 100 (P01) | delay 104, INR 100, policy P01 | Yes |
| 2 | Order ORD000047 arrived late | get_order_details, check_delay_compensation, predict_refund_risk | delay 58 min, INR 50 (P01) | delay 58, INR 50, policy P01 | Yes |
| 3 | ORD000009 reached after a long wait | get_order_details, check_delay_compensation, predict_refund_risk | delay 30 min, INR 50 (P01) | delay 30, INR 50, policy P01 | Yes |
| 4 | ORD000001 was a bit late | get_order_details, check_delay_compensation, predict_refund_risk | delay 29 min, INR 0 (P01) | delay 29, INR 0 | Yes |
| 5 | ORD000002 was fine, just checking the status | get_order_details, check_delay_compensation, predict_refund_risk | delay 8 min, INR 0 (P01) | delay 8, INR 0 | Yes |
| 6 | ORD999999 never reached me | get_order_details | N/A | order not found: only get_order_details called, polite refusal | Yes |
| 7 | Where is ORD00026? | none | N/A | malformed ID rejected, no tool called | Yes |
| 8 | How long does a card refund take? | search_policy | N/A | no order ID, search_policy used, policy P02 cited | Yes |

## 5. Single Agent or Several?

I built a single Perceive-Reason-Act-Observe agent here because all four tools run deterministically in-process over small local artifacts (`orders_clean.csv`, `model_v2.pkl`, `policy_store.json`).
Every user message also needs shared access to one conversation memory (`Memory`), and routing through one loop avoids redundant serialization.
A single loop keeps the Thought-Action-Observation trace unified for `/ask` and auditing with minimal latency.
I would split into multiple agents if the system scaled to live external APIs with separate SLAs, strict security boundaries (such as PII-redacted billing actions vs read-only policy lookup), or human-approved dispute workflows.
In that split, a **Triage & Memory Router Agent** would classify intent and resolve customer/order context, handing `{category, order_id, memory_summary}` to downstream specialists.
An **Order & Risk Agent** (`get_order_details`, `check_delay_compensation`, `predict_refund_risk`) would return structured compensation and risk JSON, while a **Policy RAG Agent** (`search_policy`) would return grounded `[Pxx]` chunks.
Finally, a **Response & Escalation Guard Agent** would receive the structured tool payload and confidence score to compose the final customer reply or trigger `P12` human escalation.
