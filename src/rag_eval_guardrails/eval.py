"""Offline retrieval and groundedness evaluation metrics (Ragas-style heuristics)."""

from __future__ import annotations

import math
from collections.abc import Sequence

from .reranking import tokenize

_STOPWORDS = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "to", "of", "in",
        "on", "for", "and", "or", "with", "as", "by", "at", "from", "that", "this",
    }
)


def precision_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    top = retrieved[:k]
    if not top:
        return 0.0
    hits = sum(1 for doc_id in top if doc_id in relevant)
    return hits / len(top)


def recall_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    if not relevant:
        return 0.0
    top = retrieved[:k]
    hits = sum(1 for doc_id in top if doc_id in relevant)
    return hits / len(relevant)


def mrr_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    for rank, doc_id in enumerate(retrieved[:k], start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    if not relevant:
        return 0.0
    dcg = 0.0
    for rank, doc_id in enumerate(retrieved[:k], start=1):
        if doc_id in relevant:
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def answer_groundedness(answer: str, contexts: Sequence[str]) -> float:
    """Measure lexical content-token support of an answer inside retrieved contexts."""
    ans_tokens = [t for t in tokenize(answer) if t not in _STOPWORDS]
    if not ans_tokens:
        return 0.0
    ctx_tokens: set[str] = set()
    for ctx in contexts:
        ctx_tokens.update(t for t in tokenize(ctx) if t not in _STOPWORDS)
    supported = sum(1 for t in ans_tokens if t in ctx_tokens)
    return supported / len(ans_tokens)


def evaluate_retrieval_case(
    retrieved: Sequence[str],
    relevant: Sequence[str],
    k: int = 3,
    answer: str | None = None,
    contexts: Sequence[str] | None = None,
) -> dict[str, float]:
    """Compute retrieval metrics and optional answer groundedness for one QA case."""
    rel_set = set(relevant)
    metrics = {
        f"precision@{k}": round(precision_at_k(retrieved, rel_set, k), 4),
        f"recall@{k}": round(recall_at_k(retrieved, rel_set, k), 4),
        f"mrr@{k}": round(mrr_at_k(retrieved, rel_set, k), 4),
        f"ndcg@{k}": round(ndcg_at_k(retrieved, rel_set, k), 4),
    }
    if answer is not None and contexts is not None:
        metrics["groundedness"] = round(answer_groundedness(answer, contexts), 4)
    return metrics


def evaluate_suite(cases: Sequence[dict], k: int = 3) -> dict[str, float]:
    """Aggregate evaluation metrics across a list of golden QA cases."""
    if not cases:
        return {}
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    for case in cases:
        row = evaluate_retrieval_case(
            retrieved=case["retrieved"],
            relevant=case["relevant"],
            k=k,
            answer=case.get("answer"),
            contexts=case.get("contexts"),
        )
        for key, value in row.items():
            totals[key] = totals.get(key, 0.0) + value
            counts[key] = counts.get(key, 0) + 1
    return {key: round(totals[key] / counts[key], 4) for key in totals}
