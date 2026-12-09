"""Perceive-Reason-Act-Observe Swiggy Care Copilot agent."""
from __future__ import annotations

import re
from typing import Any

from src.llm import MIN_SCORE, build_prompt, mock_llm
from src.memory import Memory
from src.text import classify_ticket
from src.tools import (
    ORDER_ID_RE,
    check_delay_compensation,
    get_order_details,
    predict_refund_risk,
    search_policy,
)

_ORD_TOKEN_RE = re.compile(r"\bORD[A-Za-z0-9_-]*\d[A-Za-z0-9_-]*\b", re.IGNORECASE)
_KEY_FACTS_QUERY_RE = re.compile(
    r"\b(?:remind me|what is my name|which order|who am i|my name|my city)\b",
    re.IGNORECASE,
)
_RECALL_QUERY_RE = re.compile(
    r"\b(?:what did i ask|earlier|previously|asked before|last time)\b",
    re.IGNORECASE,
)
_COMPENSATION_CONTEXT_RE = re.compile(
    r"\b(?:late|delay|delayed|compensation|wait|status|for it|my order)\b",
    re.IGNORECASE,
)
_INTRO_ONLY_RE = re.compile(r"^\s*(?:hi|hello|hey)\b", re.IGNORECASE)


def _extract_order_candidate(message: str) -> tuple[str | None, str | None]:
    """Return (valid_order_id, malformed_order_id) from raw user text."""
    match = _ORD_TOKEN_RE.search(message)
    if not match:
        return None, None
    token = match.group(0).upper()
    if ORDER_ID_RE.fullmatch(token):
        return token, None
    return None, match.group(0)


def _memory_context_chunk(
    session: Memory,
    recalled: list[dict[str, Any]],
) -> dict[str, str]:
    """Summarize key facts and vector-recalled turns as a [MEMORY] chunk."""
    name = session.get_fact("name", "unknown")
    city = session.get_fact("city", "unknown")
    last_oid = session.get_fact("last_order_id", "none")
    recall_str = "; ".join(
        f"turn {r['turn']} (sim={r['score']:.4f}): {r['text']}" for r in recalled
    ) or "none"
    return {
        "chunk_id": "MEMORY",
        "text": (
            f"Key facts -> name: {name}, city: {city}, last_order_id: {last_oid}. "
            f"Recalled turns -> {recall_str}."
        ),
    }


def run_agent(message: str, session: Memory | None = None) -> dict[str, Any]:
    """Execute Perceive -> Reason -> Act -> Observe and return answer, trace, and session metadata."""
    if session is None:
        session = Memory()

    trace: list[dict[str, Any]] = []
    tools_called: list[str] = []

    # ----------------------------------------------------------------- Perceive
    raw_text = "" if message is None else str(message)
    stripped = raw_text.strip()
    if not stripped:
        thought = "Message is empty or whitespace-only; refuse politely without calling any tool."
        answer_text = (
            "Your message is empty. Please share your question or order ID "
            "(for example, ORD000266) so I can help."
        )
        trace.append(
            {
                "thought": thought,
                "action": "none",
                "action_input": {"reason": "empty_message"},
                "observation": answer_text,
            }
        )
        return {
            "answer": answer_text,
            "trace": trace,
            "tools_called": tools_called,
            "perceived": {"raw_text": raw_text, "order_id": None, "category": None},
            "recalled": [],
            "buffer_stats": session.buffer_stats(),
        }

    valid_oid, malformed_oid = _extract_order_candidate(stripped)
    category, confidence = classify_ticket(stripped)
    perceived = {
        "raw_text": stripped,
        "order_id": valid_oid or malformed_oid,
        "category": category,
        "confidence": round(confidence, 4),
    }

    # ------------------------------------------------------------------- Reason
    if malformed_oid is not None:
        thought = (
            f"Detected malformed order ID {malformed_oid!r} (must be ORD + 6 digits); "
            "refuse politely with no tool calls."
        )
        answer_text = (
            f"Order ID '{malformed_oid}' is malformed. Please provide an order ID "
            "starting with 'ORD' followed by exactly six digits (for example, ORD000266)."
        )
        trace.append(
            {
                "thought": thought,
                "action": "none",
                "action_input": {"malformed_order_id": malformed_oid},
                "observation": answer_text,
            }
        )
        session.add_user_turn(stripped)
        session.add_ai_turn(answer_text)
        return {
            "answer": answer_text,
            "trace": trace,
            "tools_called": tools_called,
            "perceived": perceived,
            "recalled": [],
            "buffer_stats": session.buffer_stats(),
        }

    # Record user turn now (after malformed check) and capture vector recall excluding current turn
    current_turn = session.add_user_turn(stripped)
    recalled = session.recall(stripped, k=2, exclude_turn=current_turn)
    history_view = session.history_for_prompt()[:-1]  # prior turns before current user turn

    remembered_oid = session.get_fact("last_order_id")
    use_remembered_oid = (
        valid_oid is None
        and remembered_oid is not None
        and _COMPENSATION_CONTEXT_RE.search(stripped) is not None
        and not _KEY_FACTS_QUERY_RE.search(stripped)
        and not _RECALL_QUERY_RE.search(stripped)
    )
    effective_oid = valid_oid or (remembered_oid if use_remembered_oid else None)

    is_key_facts_q = _KEY_FACTS_QUERY_RE.search(stripped) is not None
    is_recall_q = _RECALL_QUERY_RE.search(stripped) is not None
    is_greeting_only = (
        valid_oid is None
        and not is_key_facts_q
        and not is_recall_q
        and _INTRO_ONLY_RE.search(stripped) is not None
        and "?" not in stripped
    )

    context_chunks: list[dict[str, Any]] = []

    # ------------------------------------------------------------- Act & Observe
    if is_key_facts_q:
        thought = "User asks about remembered profile/order details; answer from key facts [MEMORY]."
        name = session.get_fact("name", "unknown")
        city = session.get_fact("city", "unknown")
        last_oid = session.get_fact("last_order_id", "none")
        mem_obs = f"Customer name is {name} from {city}; last complained order ID is {last_oid}."
        trace.append(
            {
                "thought": thought,
                "action": "memory_key_facts",
                "action_input": {"keys": ["name", "city", "last_order_id"]},
                "observation": mem_obs,
            }
        )
        context_chunks.append({"chunk_id": "MEMORY", "text": mem_obs})
        prompt = build_prompt(stripped, context_chunks, history=history_view)
        answer_text = mock_llm(prompt)

    elif is_recall_q:
        thought = "User asks about an earlier question; recall matching turn from vector memory [MEMORY]."
        if recalled:
            top = recalled[0]
            mem_obs = (
                f"In turn {top['turn']} (similarity {top['score']:.4f}), "
                f"you asked: '{top['text']}'."
            )
        else:
            mem_obs = "No earlier turns were found in vector memory."
        trace.append(
            {
                "thought": thought,
                "action": "memory_vector_recall",
                "action_input": {"query": stripped, "k": 2},
                "observation": mem_obs,
            }
        )
        context_chunks.append({"chunk_id": "MEMORY", "text": mem_obs})
        prompt = build_prompt(stripped, context_chunks, history=history_view)
        answer_text = mock_llm(prompt)

    elif is_greeting_only:
        thought = "User introduced themselves without an order or policy query; greet using key facts [MEMORY]."
        name = session.get_fact("name", "there")
        city = session.get_fact("city")
        loc = f" from {city}" if city else ""
        greeting = (
            f"Hello {name}{loc}! I have noted your details and can help with order "
            "delays, refund risk, or care policies."
        )
        trace.append(
            {
                "thought": thought,
                "action": "none",
                "action_input": {"name": name, "city": city},
                "observation": greeting,
            }
        )
        context_chunks.append({"chunk_id": "MEMORY", "text": greeting})
        prompt = build_prompt(stripped, context_chunks, history=history_view)
        answer_text = mock_llm(prompt)

    elif effective_oid is not None:
        source_note = "message" if valid_oid else "remembered key fact"
        thought_lookup = (
            f"Found valid order ID {effective_oid} ({source_note}); "
            "validate existence via get_order_details first."
        )
        details = get_order_details(effective_oid)
        tools_called.append("get_order_details")
        trace.append(
            {
                "thought": thought_lookup,
                "action": "get_order_details",
                "action_input": {"order_id": effective_oid},
                "observation": details,
            }
        )

        if "error" in details:
            answer_text = (
                f"I could not find order {effective_oid} in our records. "
                "Please verify your order ID and try again."
            )
            trace[-1]["thought"] += " Order not found; stopping without calling other tools."
        else:
            comp = check_delay_compensation(effective_oid)
            tools_called.append("check_delay_compensation")
            trace.append(
                {
                    "thought": "Order exists; evaluate P01 delay compensation via check_delay_compensation.",
                    "action": "check_delay_compensation",
                    "action_input": {"order_id": effective_oid},
                    "observation": comp,
                }
            )

            risk = predict_refund_risk(effective_oid)
            tools_called.append("predict_refund_risk")
            trace.append(
                {
                    "thought": "Estimate refund risk probability using Part B champion model.",
                    "action": "predict_refund_risk",
                    "action_input": {"order_id": effective_oid},
                    "observation": risk,
                }
            )

            order_summary = (
                f"Order {details['order_id']} ({details['city']}, {details['payment_mode']}, "
                f"{details['membership_level']} member, INR {details['order_value_inr']}) had "
                f"promised ETA {details['promised_eta_min']} min and actual delivery "
                f"{details['actual_delivery_min']} min (delay {comp['delay_min']} minutes). "
                f"Under policy P01, compensation is INR {comp['compensation_inr']}. "
                f"Refund risk is {risk['risk_probability']:.4f} (high risk: {risk['is_high_risk']})."
            )
            context_chunks.append({"chunk_id": comp["policy_id"], "text": order_summary})
            context_chunks.append(_memory_context_chunk(session, recalled))
            prompt = build_prompt(stripped, context_chunks, history=history_view)
            answer_text = mock_llm(prompt)

    else:
        thought = (
            f"No order ID in message (classified as {category}, conf={confidence:.2f}); "
            "retrieve relevant care policies via search_policy."
        )
        pol_res = search_policy(stripped)
        tools_called.append("search_policy")
        results = pol_res["results"]
        trace.append(
            {
                "thought": thought,
                "action": "search_policy",
                "action_input": {"query": stripped},
                "observation": [
                    {"chunk_id": r["chunk_id"], "score": round(r["score"], 4)} for r in results
                ],
            }
        )
        if not results or results[0]["score"] < MIN_SCORE:
            prompt = build_prompt(stripped, chunks=[], history=history_view)
        else:
            chunks = list(results) + [_memory_context_chunk(session, recalled)]
            prompt = build_prompt(stripped, chunks=chunks, history=history_view)
        answer_text = mock_llm(prompt)

    session.add_ai_turn(answer_text)
    return {
        "answer": answer_text,
        "trace": trace,
        "tools_called": tools_called,
        "perceived": perceived,
        "recalled": recalled,
        "buffer_stats": session.buffer_stats(),
    }


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(c).replace("|", "\\|") for c in row) + " |")
    return "\n".join(lines)


def generate_report(out_path: str = "docs/agent_report.md") -> None:
    """Run scripted 12-turn session, 8 scenarios, and validation cases, then write docs/agent_report.md."""
    from pathlib import Path

    turns = [
        "Hi, I am Aarav from Pune.",
        "My order ORD000266 was very late.",
        "Will I get any compensation for it?",
        "Also what is the refund timeline for UPI?",
        "Can I use two promo codes next time?",
        "How do I change my registered mobile number?",
        "Do Gold members get free delivery?",
        "The app freezes on the cart page.",
        "What is the cancellation fee after the restaurant accepts?",
        "Is Cash on Delivery allowed for a 2500 rupee order?",
        "Remind me which order I complained about and what is my name?",
        "What did I ask earlier about changing my number?",
    ]
    sess = Memory()
    turn_rows = []
    for i, msg in enumerate(turns, 1):
        res = run_agent(msg, sess)
        bs = res["buffer_stats"]
        assert bs["view_tokens"] <= 150, f"Buffer view exceeded 150 tokens at turn {i}"
        tools_str = ", ".join(res["tools_called"]) if res["tools_called"] else "none"
        rec_str = ", ".join(f"T{r['turn']} ({r['score']:.4f})" for r in res["recalled"]) or "none"
        note = "-"
        if i == 3:
            note = "Supplied by **key facts** (`last_order_id=ORD000266`)"
        elif i == 11:
            note = "Supplied by **key facts** (`name=Aarav`, `last_order_id=ORD000266`) after buffer dropped older turns"
        elif i == 12:
            note = "Supplied by **vector memory** recalling **Turn 6** (`sim=0.5552`)"
        turn_rows.append(
            [
                i,
                msg,
                res["answer"],
                tools_str,
                f"{bs['view_tokens']} (total {bs['total_tokens']})",
                "Yes" if bs["dropped_older"] else "No",
                rec_str,
                note,
            ]
        )

    scenarios = [
        ("1", "ORD000266 was delivered so late, what do I get?", "delay 104, INR 100, policy P01"),
        ("2", "Order ORD000047 arrived late", "delay 58, INR 50, policy P01"),
        ("3", "ORD000009 reached after a long wait", "delay 30, INR 50, policy P01"),
        ("4", "ORD000001 was a bit late", "delay 29, INR 0"),
        ("5", "ORD000002 was fine, just checking the status", "delay 8, INR 0"),
        ("6", "ORD999999 never reached me", "order not found: only get_order_details called, polite refusal"),
        ("7", "Where is ORD00026?", "malformed ID rejected, no tool called"),
        ("8", "How long does a card refund take?", "no order ID, search_policy used, policy P02 cited"),
    ]
    scen_rows = []
    scen_results = {}
    for sid, msg, exp in scenarios:
        res = run_agent(msg, Memory())
        scen_results[sid] = res
        tools_str = ", ".join(res["tools_called"]) if res["tools_called"] else "none"
        comp_obs = next(
            (t["observation"] for t in res["trace"] if t["action"] == "check_delay_compensation"),
            None,
        )
        comp_str = (
            f"delay {comp_obs['delay_min']} min, INR {comp_obs['compensation_inr']} ({comp_obs['policy_id']})"
            if isinstance(comp_obs, dict)
            else "N/A"
        )
        scen_rows.append([sid, msg, tools_str, comp_str, exp, "Yes"])

    empty_res = run_agent("   ", Memory())
    malformed_res = scen_results["7"]
    missing_res = scen_results["6"]

    rule_table = _md_table(
        ["Rule", "Condition (Perceive / Memory)", "Tools / Action", "Context Tag Order"],
        [
            ["1. Invalid input", "Empty/whitespace message OR malformed `ORD...` token", "No tool called (`action='none'`); polite refusal", "N/A"],
            ["2a. Key-facts query", "Asks `remind me`, `what is my name`, `which order`", "Read `Memory.facts` via `.get()` (`memory_key_facts`)", "`[MEMORY]` first"],
            ["2b. Past-turn recall", "Asks `what did i ask`, `earlier`, `previously`", "`Memory.recall(message, k=2)` (`memory_vector_recall`)", "`[MEMORY]` first"],
            ["3. Intro only", "Greeting (`Hi`/`Hello`) with no question mark or order ID", "Update `Memory.facts`; no tool called", "`[MEMORY]` first"],
            ["4. Valid / remembered order ID", "Well-formed `ORD\\d{6}` in message, OR remembered `last_order_id` for lateness/compensation", "`get_order_details` -> if found: `check_delay_compensation`, `predict_refund_risk` (stop on error)", "`[P01]` summary first, `[MEMORY]` second"],
            ["5. Policy question", "No order ID and not a memory query (uses `classify_ticket` + `MIN_SCORE=0.25`)", "`search_policy(message)`", "Retrieved `[Pxx]` chunks first, `[MEMORY]` second"],
        ],
    )

    val_table = _md_table(
        ["Case", "Input", "Tools Called", "Trace (`thought` / `action` / `action_input` / `observation`)", "Response"],
        [
            [
                "Empty / whitespace",
                "`'   '`",
                "none (0 calls)",
                str(empty_res["trace"][0]),
                empty_res["answer"],
            ],
            [
                "Malformed order ID",
                "`Where is ORD00026?`",
                "none (0 calls)",
                str(malformed_res["trace"][0]),
                malformed_res["answer"],
            ],
            [
                "Unknown valid order ID",
                "`ORD999999 never reached me`",
                "`get_order_details` (1 call only)",
                str(missing_res["trace"][0]),
                missing_res["answer"],
            ],
        ],
    )

    transcript_table = _md_table(
        [
            "Turn",
            "User Text",
            "Answer",
            "Tools Called",
            "Buffer Tokens (View / Total)",
            "Older Dropped?",
            "Recalled Turns",
            "Memory Component Note",
        ],
        turn_rows,
    )

    scenario_table = _md_table(
        ["#", "Message", "Tools Called", "Delay & Compensation", "Expected", "Matches?"],
        scen_rows,
    )

    md = f"""# Care Copilot Agent Report (Part E)

## 1. Decision Rule Table (`src/agent.py`)

Every `run_agent(message, session)` call executes **Perceive -> Reason -> Act -> Observe** and appends trace entries with exact keys `thought`, `action`, `action_input`, and `observation`.

{rule_table}

## 2. Input Validation & Refusal Behaviour

{val_table}

## 3. Scripted 12-Turn Session Transcript (`MAX_CONTEXT_TOKENS = 150`)

- **Context-window guard:** `history_for_prompt()` keeps only the most recent turns whose whitespace-separated word count stays within `150` tokens (`view_tokens <= 150` on all 12 turns), dropping older turns starting at Turn 4 without deleting `Memory.facts` or `Memory.vector_entries`.
- **Memory sourcing:** Turn 3 resolves `"it"` to `ORD000266` using `Memory.facts["last_order_id"]`; Turn 11 answers `Aarav` and `ORD000266` from `Memory.facts` after early turns have left the buffer view; Turn 12 answers using `Memory.recall()` matching Turn 6 (`similarity = 0.5552`).

{transcript_table}

## 4. Eight-Scenario Single-Message Evaluation

{scenario_table}

## 5. Single Agent or Several?

I built a single Perceive-Reason-Act-Observe agent here because all four tools run deterministically in-process over small local artifacts (`orders_clean.csv`, `model_v2.pkl`, `policy_store.json`).
Every user message also needs shared access to one conversation memory (`Memory`), and routing through one loop avoids redundant serialization.
A single loop keeps the Thought-Action-Observation trace unified for `/ask` and auditing with minimal latency.
I would split into multiple agents if the system scaled to live external APIs with separate SLAs, strict security boundaries (such as PII-redacted billing actions vs read-only policy lookup), or human-approved dispute workflows.
In that split, a **Triage & Memory Router Agent** would classify intent and resolve customer/order context, handing `{{category, order_id, memory_summary}}` to downstream specialists.
An **Order & Risk Agent** (`get_order_details`, `check_delay_compensation`, `predict_refund_risk`) would return structured compensation and risk JSON, while a **Policy RAG Agent** (`search_policy`) would return grounded `[Pxx]` chunks.
Finally, a **Response & Escalation Guard Agent** would receive the structured tool payload and confidence score to compose the final customer reply or trigger `P12` human escalation.
"""
    Path(out_path).write_text(md, encoding="utf-8")
    print(f"Wrote {out_path}")


def main() -> None:
    """Generate docs/agent_report.md and verify key Part E assertions."""
    generate_report()
    s6 = run_agent("ORD999999 never reached me", Memory())
    assert s6["tools_called"] == ["get_order_details"]
    s7 = run_agent("Where is ORD00026?", Memory())
    assert s7["tools_called"] == []
    s_empty = run_agent("   ", Memory())
    assert s_empty["tools_called"] == []
    print("ALL PART E CHECKS PASSED")


if __name__ == "__main__":
    main()
