"""Policy chunking, embedding store, cosine retrieval, and RAG evaluation."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity

from src.text import embed_texts

POLICIES_PATH = Path("data/raw/policies.md")
STORE_PATH = Path("data/processed/policy_store.json")
RAG_REPORT_PATH = Path("docs/rag_report.md")

IN_SCOPE_EVAL = [
    (1, "My food reached after an hour, do I get anything for the wait?", "P01"),
    (2, "How long until the money is back in my bank account after cancelling?", "P02"),
    (3, "They forgot to include my raita", "P03"),
    (4, "The biryani was stone cold and soggy when it arrived", "P04"),
    (5, "Amount debited from my UPI but the order did not go through", "P05"),
    (6, "Can I pay by cash for a 3000 rupee order?", "P06"),
    (7, "I changed my mind right after placing the order, any charge?", "P07"),
    (8, "Can I use two coupons together?", "P08"),
    (9, "I got a new SIM and need to update my registered number", "P09"),
    (10, "The app freezes whenever I open the cart", "P10"),
    (11, "Do Gold members pay delivery fee on small orders?", "P11"),
    (12, "Nobody solved my issue for three days, who do I talk to?", "P12"),
]

OUT_OF_SCOPE_QUERIES = [
    "What is the capital of Australia?",
    "Recommend a good laptop under 60000 rupees",
    "How do I invest in mutual funds?",
]


def load_policies_text(path: str | Path = POLICIES_PATH) -> str:
    """Read raw policies markdown file."""
    return Path(path).read_text(encoding="utf-8")


def chunk_by_section(text: str) -> list[dict[str, Any]]:
    """Split policies handbook into one chunk per policy section (P01 to P12)."""
    pattern = re.compile(r"(^## (P\d{2})\b.*?)(?=^## P\d{2}\b|\Z)", re.MULTILINE | re.DOTALL)
    chunks: list[dict[str, Any]] = []
    for match in pattern.finditer(text):
        section_text = match.group(1).strip()
        policy_id = match.group(2)
        start = match.start(1)
        end = start + len(section_text)
        chunks.append(
            {
                "chunk_id": policy_id,
                "text": section_text,
                "start": start,
                "end": end,
            }
        )
    return chunks


def chunk_fixed_size(text: str, size: int = 200) -> list[dict[str, Any]]:
    """Cut the entire handbook text into fixed-size 200-character chunks."""
    chunks: list[dict[str, Any]] = []
    for idx, start in enumerate(range(0, len(text), size), start=1):
        end = min(start + size, len(text))
        chunks.append(
            {
                "chunk_id": f"F{idx:02d}",
                "text": text[start:end],
                "start": start,
                "end": end,
            }
        )
    return chunks


def cosine_sim(a: np.ndarray | list[float], b: np.ndarray | list[float]) -> float:
    """Compute cosine similarity manually via dot product divided by product of L2 norms."""
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom == 0.0:
        return 0.0
    return float(np.dot(va, vb) / denom)


def build_store(
    chunks: list[dict[str, Any]],
    save_path: str | Path | None = STORE_PATH,
) -> list[dict[str, Any]]:
    """Embed chunks with all-MiniLM-L6-v2 and optionally persist plain JSON store."""
    texts = [c["text"] for c in chunks]
    vectors = embed_texts(texts)
    assert vectors.shape[1] == 384, f"Expected 384 embedding columns, got {vectors.shape[1]}"

    store: list[dict[str, Any]] = []
    for chunk, vec in zip(chunks, vectors):
        entry = {
            "chunk_id": chunk["chunk_id"],
            "text": chunk["text"],
            "vector": [float(v) for v in vec],
        }
        if "start" in chunk and "end" in chunk:
            entry["start"] = int(chunk["start"])
            entry["end"] = int(chunk["end"])
        store.append(entry)

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(store, indent=2), encoding="utf-8")
    return store


def load_store(path: str | Path = STORE_PATH) -> list[dict[str, Any]]:
    """Load persisted policy chunk store from disk (building if missing)."""
    p = Path(path)
    if not p.exists():
        chunks = chunk_by_section(load_policies_text())
        return build_store(chunks, save_path=p)
    return json.loads(p.read_text(encoding="utf-8"))


def retrieve(
    query: str,
    k: int = 3,
    store: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Embed query, score every chunk by cosine_sim, and return top k sorted descending."""
    if store is None:
        store = load_store()
    q_vec = embed_texts([query])[0]
    scored = []
    for entry in store:
        score = cosine_sim(q_vec, entry["vector"])
        item = {
            "chunk_id": entry["chunk_id"],
            "text": entry["text"],
            "score": score,
        }
        if "start" in entry and "end" in entry:
            item["start"] = entry["start"]
            item["end"] = entry["end"]
        scored.append(item)
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:k]


def _keyword_tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w for w in words if w not in ENGLISH_STOP_WORDS]


def retrieve_keyword(
    query: str,
    k: int = 3,
    chunks: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Keyword baseline scoring each chunk by overlapping non-stop-word query terms."""
    if chunks is None:
        chunks = load_store()
    q_words = set(_keyword_tokens(query))
    scored = []
    for entry in chunks:
        c_words = set(_keyword_tokens(entry["text"]))
        overlap = len(q_words & c_words)
        scored.append(
            {
                "chunk_id": entry["chunk_id"],
                "text": entry["text"],
                "score": float(overlap),
            }
        )
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:k]


def _fixed_matches_policy(fixed_item: dict[str, Any], policy_span: tuple[int, int]) -> bool:
    return max(fixed_item["start"], policy_span[0]) < min(fixed_item["end"], policy_span[1])


def _overlapping_policies(fixed_item: dict[str, Any], section_spans: dict[str, tuple[int, int]]) -> list[str]:
    return [
        pid
        for pid, span in sorted(section_spans.items())
        if _fixed_matches_policy(fixed_item, span)
    ]


def verify_cosine_implementation(store: list[dict[str, Any]]) -> float:
    """Verify cosine_sim matches sklearn cosine_similarity within 1e-6 on 20+ vector pairs."""
    vecs = np.array([entry["vector"] for entry in store], dtype=np.float64)
    max_diff = 0.0
    pair_count = 0
    for i in range(len(vecs)):
        for j in range(i + 1, len(vecs)):
            manual = cosine_sim(vecs[i], vecs[j])
            lib = float(cosine_similarity(vecs[i : i + 1], vecs[j : j + 1])[0, 0])
            diff = abs(manual - lib)
            max_diff = max(max_diff, diff)
            pair_count += 1
    assert pair_count >= 20, f"Expected >=20 pairs, checked {pair_count}"
    assert max_diff < 1e-6, f"cosine_sim discrepancy {max_diff} >= 1e-6"
    return max_diff


def evaluate_retrieval() -> dict[str, Any]:
    """Run chunking, store creation, cosine checks, and 12-question + OOS evaluations."""
    raw_text = load_policies_text()
    section_chunks = chunk_by_section(raw_text)
    assert len(section_chunks) == 12, f"Expected 12 section chunks, got {len(section_chunks)}"
    fixed_chunks = chunk_fixed_size(raw_text, size=200)

    section_store = build_store(section_chunks, save_path=STORE_PATH)
    fixed_store = build_store(fixed_chunks, save_path=None)
    max_cos_diff = verify_cosine_implementation(section_store)

    section_spans = {c["chunk_id"]: (c["start"], c["end"]) for c in section_chunks}

    eval_rows = []
    sec_hit1 = sec_hit3 = 0
    fix_hit1 = fix_hit3 = 0
    kw_hit1 = kw_hit3 = 0

    for qid, question, expected_pid in IN_SCOPE_EVAL:
        sec_top = retrieve(question, k=3, store=section_store)
        fix_top = retrieve(question, k=3, store=fixed_store)
        kw_top = retrieve_keyword(question, k=3, chunks=section_store)

        sec_ids = [r["chunk_id"] for r in sec_top]
        if sec_ids[0] == expected_pid:
            sec_hit1 += 1
        if expected_pid in sec_ids:
            sec_hit3 += 1

        exp_span = section_spans[expected_pid]
        if _fixed_matches_policy(fix_top[0], exp_span):
            fix_hit1 += 1
        if any(_fixed_matches_policy(r, exp_span) for r in fix_top):
            fix_hit3 += 1

        kw_ids = [r["chunk_id"] for r in kw_top]
        if kw_top[0]["score"] > 0 and kw_ids[0] == expected_pid:
            kw_hit1 += 1
        if any(r["score"] > 0 and r["chunk_id"] == expected_pid for r in kw_top):
            kw_hit3 += 1

        fix_top1_pids = _overlapping_policies(fix_top[0], section_spans)
        eval_rows.append(
            {
                "id": qid,
                "question": question,
                "expected": expected_pid,
                "sec_top1": sec_ids[0],
                "sec_top1_score": sec_top[0]["score"],
                "sec_top3": sec_ids,
                "fix_top1": f"{fix_top[0]['chunk_id']} ({'/'.join(fix_top1_pids) or 'header'})",
                "fix_top1_match": _fixed_matches_policy(fix_top[0], exp_span),
                "fix_top1_score": fix_top[0]["score"],
                "kw_top1": kw_ids[0] if kw_top[0]["score"] > 0 else "NONE",
                "kw_top1_score": int(kw_top[0]["score"]),
            }
        )

    oos_rows = []
    for q in OUT_OF_SCOPE_QUERIES:
        top = retrieve(q, k=1, store=section_store)[0]
        oos_rows.append(
            {
                "question": q,
                "top1_id": top["chunk_id"],
                "top1_score": top["score"],
            }
        )

    return {
        "n_section_chunks": len(section_chunks),
        "n_fixed_chunks": len(fixed_chunks),
        "fixed_chunks": fixed_chunks,
        "max_cos_diff": max_cos_diff,
        "sec_hit1": sec_hit1,
        "sec_hit3": sec_hit3,
        "fix_hit1": fix_hit1,
        "fix_hit3": fix_hit3,
        "kw_hit1": kw_hit1,
        "kw_hit3": kw_hit3,
        "eval_rows": eval_rows,
        "oos_rows": oos_rows,
    }


def main() -> None:
    """Build policy store and print retrieval evaluation summary."""
    res = evaluate_retrieval()
    print(f"Section chunks: {res['n_section_chunks']}, Fixed chunks: {res['n_fixed_chunks']}")
    print(f"Max cosine_sim diff vs sklearn: {res['max_cos_diff']:.2e}")
    print(f"Section  hit@1={res['sec_hit1']}/12, hit@3={res['sec_hit3']}/12")
    print(f"Fixed200 hit@1={res['fix_hit1']}/12, hit@3={res['fix_hit3']}/12")
    print(f"Keyword  hit@1={res['kw_hit1']}/12, hit@3={res['kw_hit3']}/12")
    print("\nIn-scope top-1:")
    for r in res["eval_rows"]:
        print(
            f"  Q{r['id']:02d} exp={r['expected']} | sec={r['sec_top1']}({r['sec_top1_score']:.4f}) "
            f"| fix={r['fix_top1']}({r['fix_top1_match']},{r['fix_top1_score']:.4f}) "
            f"| kw={r['kw_top1']}({r['kw_top1_score']})"
        )
    print("\nOut-of-scope top-1:")
    for r in res["oos_rows"]:
        print(f"  {r['top1_id']} ({r['top1_score']:.4f}): {r['question']}")


if __name__ == "__main__":
    main()
