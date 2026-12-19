"""Zero-dependency toolkit for RAG chunking, hybrid re-ranking, guardrails, and eval."""

from .chunking import chunk_fixed, chunk_markdown_headers, chunk_sentences
from .eval import (
    answer_groundedness,
    evaluate_retrieval_case,
    evaluate_suite,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from .guardrails import (
    GuardrailResult,
    check_prompt_injection,
    redact_pii,
    validate_readonly_sql,
)
from .reranking import hybrid_rerank, reciprocal_rank_fusion

__all__ = [
    "GuardrailResult",
    "answer_groundedness",
    "check_prompt_injection",
    "chunk_fixed",
    "chunk_markdown_headers",
    "chunk_sentences",
    "evaluate_retrieval_case",
    "evaluate_suite",
    "hybrid_rerank",
    "mrr_at_k",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
    "reciprocal_rank_fusion",
    "redact_pii",
    "validate_readonly_sql",
]
