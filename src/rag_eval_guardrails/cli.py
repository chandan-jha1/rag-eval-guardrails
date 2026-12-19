"""Command-line runner for golden QA retrieval evaluation with optional CI regression gates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .eval import evaluate_suite


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a golden QA RAG dataset.")
    parser.add_argument("--dataset", required=True, help="Path to golden QA JSON file.")
    parser.add_argument("--k", type=int, default=3, help="Cutoff K for retrieval metrics.")
    parser.add_argument("--min-recall", type=float, default=None, help="Fail if recall@k is below threshold.")
    parser.add_argument("--min-mrr", type=float, default=None, help="Fail if mrr@k is below threshold.")
    parser.add_argument("--min-groundedness", type=float, default=None, help="Fail if groundedness is below threshold.")
    args = parser.parse_args(argv)

    payload = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    summary = evaluate_suite(payload["cases"], k=args.k)

    failures: list[str] = []
    checks = [
        (f"recall@{args.k}", args.min_recall),
        (f"mrr@{args.k}", args.min_mrr),
        ("groundedness", args.min_groundedness),
    ]
    for metric_name, threshold in checks:
        if threshold is not None and summary.get(metric_name, 0.0) < threshold:
            failures.append(f"{metric_name}={summary.get(metric_name, 0.0):.4f} < {threshold:.4f}")

    result = {
        "num_cases": len(payload["cases"]),
        "k": args.k,
        "metrics": summary,
        "gate_passed": len(failures) == 0,
        "failures": failures,
    }
    print(json.dumps(result, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
