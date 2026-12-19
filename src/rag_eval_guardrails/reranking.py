"""Hybrid scoring and rank-fusion helpers for RAG retrieval."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


def tokenize(text: str) -> list[str]:
    return [tok.lower() for tok in _TOKEN_RE.findall(text)]


def cosine_similarity(vec_a: Counter[str], vec_b: Counter[str]) -> float:
    if not vec_a or not vec_b:
        return 0.0
    common = set(vec_a) & set(vec_b)
    dot = sum(vec_a[t] * vec_b[t] for t in common)
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[str]],
    k: int = 60,
    top_n: int | None = None,
) -> list[tuple[str, float]]:
    """Combine multiple ranked ID lists using Reciprocal Rank Fusion (RRF)."""
    if k <= 0:
        raise ValueError("k must be positive")
    scores: dict[str, float] = {}
    for ranking in ranked_lists:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)

    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return ordered[:top_n] if top_n is not None else ordered


def hybrid_rerank(
    query: str,
    candidates: Iterable[tuple[str, str]],
    alpha: float = 0.6,
    top_k: int = 5,
) -> list[tuple[str, float]]:
    """Re-rank (doc_id, text) candidates blending cosine term similarity and query coverage."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1")

    q_tokens = tokenize(query)
    if not q_tokens:
        return []
    q_counts = Counter(q_tokens)
    q_unique = set(q_tokens)

    scored: list[tuple[str, float]] = []
    for doc_id, text in candidates:
        d_tokens = tokenize(text)
        d_counts = Counter(d_tokens)
        cos = cosine_similarity(q_counts, d_counts)
        coverage = len(q_unique & set(d_tokens)) / len(q_unique)
        score = alpha * cos + (1.0 - alpha) * coverage
        scored.append((doc_id, round(score, 6)))

    scored.sort(key=lambda item: (-item[1], item[0]))
    return scored[:top_k]
