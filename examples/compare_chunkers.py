"""Compare fixed, sentence-aware, and Markdown-header chunking strategies."""

from __future__ import annotations

from rag_eval_guardrails import chunk_fixed, chunk_markdown_headers, chunk_sentences

SAMPLE_DOC = """# Retrieval Pipeline
Hybrid search combines sparse lexical matching with graph traversal. Reciprocal Rank Fusion merges ranked candidate lists without fragile score calibration.

## Evaluation
Offline regression gates benchmark Recall@K, MRR@K, and answer groundedness against curated golden QA sets before promoting changes to production.

## Guardrails
Every autonomous agent runs behind prompt-injection checks, typed PII redaction, and read-only SQL validation blocking write or DDL statements.
"""


def main() -> None:
    strategies = {
        "fixed(180,30)": chunk_fixed(SAMPLE_DOC, doc_id="demo", chunk_size=180, overlap=30),
        "sentence(220,1)": chunk_sentences(SAMPLE_DOC, doc_id="demo", max_chars=220, overlap_sentences=1),
        "markdown(300)": chunk_markdown_headers(SAMPLE_DOC, doc_id="demo", max_chars=300),
    }
    print(f"{'Strategy':<18}  {'Chunks':>6}  {'Avg chars':>9}  {'Max chars':>9}")
    print("-" * 48)
    for name, chunks in strategies.items():
        lengths = [len(c.text) for c in chunks]
        print(f"{name:<18}  {len(chunks):>6}  {sum(lengths)/len(lengths):>9.1f}  {max(lengths):>9}")


if __name__ == "__main__":
    main()
