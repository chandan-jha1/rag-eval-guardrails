# rag-eval-guardrails

Small Python library (stdlib only) with a few helpers I keep needing in RAG pipelines:

- `chunking.py`: fixed-size overlap, sentence-boundary, and markdown-heading splitters.
- `reranking.py`: Reciprocal Rank Fusion (`RRF`) and a cosine/coverage re-ranker.
- `guardrails.py`: prompt-injection regex checks, PII masking (`EMAIL`, `PHONE`, `SSN`, `CARD`), and read-only SQL validation (blocks DDL/DML and stacked statements).
- `eval.py` + `cli.py`: `Precision@K`, `Recall@K`, `MRR@K`, `NDCG@K`, and lexical groundedness, with threshold flags to fail CI on regressions.

Use this alongside LLM-judge evals like Ragas or DeepEval when you want fast, deterministic checks in CI.

## Commands

```bash
# tests
PYTHONPATH=src python3 -m unittest discover -s tests -v

# run golden QA suite with CI thresholds
PYTHONPATH=src python3 -m rag_eval_guardrails.cli \
  --dataset data/golden_qa.json --k 3 \
  --min-recall 0.9 --min-mrr 0.75 --min-groundedness 0.70

# compare chunkers on sample markdown
PYTHONPATH=src python3 examples/compare_chunkers.py
```

```text
Strategy            Chunks  Avg chars  Max chars
------------------------------------------------
fixed(180,30)            4      146.5        180
sentence(220,1)          4      145.2        177
markdown(300)            3      164.7        177
```

## Example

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
