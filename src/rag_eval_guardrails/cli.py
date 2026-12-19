"""Command-line runner for golden QA retrieval evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .eval import evaluate_suite


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a golden QA RAG dataset.")
    parser.add_argument("--dataset", required=True, help="Path to golden QA JSON file.")
    parser.add_argument("--k", type=int, default=3, help="Cutoff K for retrieval metrics.")
    args = parser.parse_args()

    payload = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    summary = evaluate_suite(payload["cases"], k=args.k)
    print(json.dumps({"num_cases": len(payload["cases"]), "k": args.k, "metrics": summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
