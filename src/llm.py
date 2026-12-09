"""Prompt builder, deterministic mock LLM, and RAG answer entry point."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from src.rag import retrieve

SYSTEM_PROMPT_PATH = Path("prompts/system_prompt.md")
MIN_SCORE = 0.25
INSUFFICIENT_MARKER = (
    "INSUFFICIENT_CONTEXT: No relevant policy chunks met the minimum similarity threshold."
)
REFUSAL_TEXT = "No policy found for this question."


def _format_tag(chunk_id: str) -> str:
    clean_id = str(chunk_id).strip().strip("[]")
    return f"[{clean_id}]"


def _normalize_chunk(chunk: dict[str, Any] | tuple[Any, ...]) -> tuple[str, str]:
    if isinstance(chunk, dict):
        cid = str(chunk.get("chunk_id", "UNKNOWN"))
        text = str(chunk.get("text", "")).strip()
        return cid, text
    if isinstance(chunk, (tuple, list)) and len(chunk) >= 2:
        return str(chunk[0]), str(chunk[1]).strip()
    return "UNKNOWN", str(chunk).strip()


def build_prompt(
    query: str,
    chunks: list[dict[str, Any] | tuple[Any, ...]],
    history: list[dict[str, str] | str] | None = None,
) -> str:
    """Build a structured prompt with Goal, Context, Constraint, Format, and Example sections."""
    static_text = SYSTEM_PROMPT_PATH.read_text(encoding="utf-8")
    goal_part, rest = static_text.split("Constraint:", 1)
    constraint_and_after = "Constraint:" + rest

    if not chunks:
        context_body = INSUFFICIENT_MARKER
    else:
        formatted_chunks = []
        for ch in chunks:
            cid, text = _normalize_chunk(ch)
            single_line = " ".join(text.splitlines()).strip()
            formatted_chunks.append(f"{_format_tag(cid)} {single_line}")
        context_body = "\n".join(formatted_chunks)

    history_block = ""
    if history:
        hist_lines = []
        for item in history:
            if isinstance(item, dict):
                role = item.get("role", "turn")
                content = item.get("content") or item.get("text", "")
                hist_lines.append(f"- {role}: {content}")
            else:
                hist_lines.append(f"- {item}")
        history_block = "History:\n" + "\n".join(hist_lines) + "\n\n"

    return (
        f"{goal_part.strip()}\n\n"
        f"{history_block}"
        f"Context:\n{context_body}\n\n"
        f"{constraint_and_after.strip()}\n\n"
        f"Query:\n{query.strip()}\n"
    )


def _extract_context_section(prompt: str) -> str:
    match = re.search(
        r"Context:\s*(.*?)(?:\n\s*(?:Constraint:|Format:|Example:|Query:)|\Z)",
        prompt,
        flags=re.DOTALL,
    )
    return match.group(1).strip() if match else ""


def mock_llm(prompt: str) -> str:
    """Deterministically answer from the first Context chunk, or refuse if insufficient."""
    context = _extract_context_section(prompt)
    if not context or INSUFFICIENT_MARKER in context or "INSUFFICIENT_CONTEXT" in context:
        return REFUSAL_TEXT

    first_line = next((ln.strip() for ln in context.splitlines() if ln.strip()), "")
    tag_match = re.match(r"^\[([A-Za-z0-9_-]+)\]\s*(.+)$", first_line)
    if not tag_match:
        return REFUSAL_TEXT

    tag = tag_match.group(1)
    body = tag_match.group(2).strip()
    # Strip leading markdown header prefix if present (e.g., "## P05 - Title ...")
    body = re.sub(r"^##\s*P\d{2}\s*-\s*", "", body).strip()

    words = body.split()
    if len(words) > 70:
        body = " ".join(words[:70]).rstrip(",;:") + "..."

    return f"{body} [{tag}]"


def answer(query: str, k: int = 3, min_score: float = MIN_SCORE) -> str:
    """Retrieve top policy chunks, gate by MIN_SCORE, build prompt, and call mock_llm."""
    chunks = retrieve(query, k=k)
    if not chunks or chunks[0]["score"] < min_score:
        prompt = build_prompt(query, chunks=[], history=None)
    else:
        prompt = build_prompt(query, chunks=chunks, history=None)
    return mock_llm(prompt)


def main() -> None:
    """Smoke-check prompt sections, memory tag handling, and hallucination gating."""
    from src.rag import IN_SCOPE_EVAL, OUT_OF_SCOPE_QUERIES

    sample_prompt = build_prompt(
        "Test query",
        chunks=[{"chunk_id": "MEMORY", "text": "Customer prefers wallet credit."}],
    )
    for section in ("Goal:", "Context:", "Constraint:", "Format:", "Example:"):
        assert section in sample_prompt, f"Missing section {section}"
    mem_reply = mock_llm(sample_prompt)
    assert mem_reply.endswith("[MEMORY]"), f"Expected [MEMORY] suffix, got {mem_reply}"

    in_scope_correct = 0
    for qid, q, expected in IN_SCOPE_EVAL:
        resp = answer(q)
        ok = resp.endswith(f"[{expected}]")
        if ok:
            in_scope_correct += 1
        print(f"Q{qid:02d} ({expected}): {resp}")

    oos_refused = 0
    for q in OUT_OF_SCOPE_QUERIES:
        resp = answer(q)
        if resp == REFUSAL_TEXT:
            oos_refused += 1
        print(f"OOS: {q!r} -> {resp!r}")

    print(f"\nIn-scope correct policy: {in_scope_correct}/12, OOS refused: {oos_refused}/3")
    assert oos_refused == 3, f"Expected 3/3 OOS refusals, got {oos_refused}"


if __name__ == "__main__":
    main()
