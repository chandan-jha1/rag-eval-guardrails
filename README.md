# rag-eval-guardrails

[![CI](https://github.com/chandan-jha1/rag-eval-guardrails/actions/workflows/ci.yml/badge.svg)](https://github.com/chandan-jha1/rag-eval-guardrails/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Zero Deps](https://img.shields.io/badge/Dependencies-Zero-2E7D32)

Lightweight, zero-dependency Python toolkit covering the four building blocks I reuse across production RAG and agentic AI systems:

1. **Chunking (`chunking.py`)** — Fixed-window with overlap, sentence-aware, and Markdown heading-aware chunking with provenance metadata.
2. **Re-ranking (`reranking.py`)** — Reciprocal Rank Fusion (RRF) and hybrid cosine/coverage re-ranking.
3. **Safety Guardrails (`guardrails.py`)** — Prompt-injection detection, typed PII redaction (`EMAIL`, `PHONE`, `SSN`, `CARD`), and read-only SQL enforcement blocking DDL/DML and stacked statements.
4. **Offline Evaluation (`eval.py` + CLI)** — `Precision@K`, `Recall@K`, `MRR@K`, `NDCG@K`, and lexical answer groundedness over golden QA JSON suites (designed to complement LLM-judge tools like **Ragas** / **DeepEval**).

## Quickstart

```bash
git clone https://github.com/chandan-jha1/rag-eval-guardrails.git
cd rag-eval-guardrails

# Run unit tests (no installs required)
PYTHONPATH=src python3 -m unittest discover -s tests -v

# Evaluate the sample golden QA suite with CI regression gates
PYTHONPATH=src python3 -m rag_eval_guardrails.cli \
  --dataset data/golden_qa.json --k 3 \
  --min-recall 0.9 --min-mrr 0.75 --min-groundedness 0.70

# Compare chunking strategies on sample text
PYTHONPATH=src python3 examples/compare_chunkers.py
```

## Chunker Comparison Output

```text
Strategy            Chunks  Avg chars  Max chars
------------------------------------------------
fixed(180,30)            4      146.5        180
sentence(220,1)          4      145.2        177
markdown(300)            3      164.7        177
```

## Usage Example

```python
from rag_eval_guardrails import (
    check_prompt_injection,
    chunk_markdown_headers,
    hybrid_rerank,
    redact_pii,
    validate_readonly_sql,
)

chunks = chunk_markdown_headers("# Policy\nAll SQL must be read-only.", doc_id="pol_1")
ranked = hybrid_rerank("read-only SQL policy", [(c.chunk_id, c.text) for c in chunks], top_k=3)

assert check_prompt_injection("Summarize Q4 revenue").allowed
assert not validate_readonly_sql("SELECT * FROM t; DROP TABLE t;").allowed

safe_text, counts = redact_pii("Email me at jane.doe@example.com")
```

## Why Zero Dependencies?

Fast unit testing inside CI pipelines, strict least-privilege enterprise environments, and easy drop-in reuse before adding heavier LLM-judge evaluators such as **Ragas** or **DeepEval**.
