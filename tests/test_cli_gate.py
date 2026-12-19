import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from rag_eval_guardrails.cli import main as cli_main

DATASET = str(Path(__file__).resolve().parent.parent / "data" / "golden_qa.json")


class TestCliQualityGate(unittest.TestCase):
    def test_gate_passes_when_thresholds_met(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["--dataset", DATASET, "--k", "3", "--min-recall", "0.9", "--min-mrr", "0.7"])
        payload = json.loads(buf.getvalue())
        self.assertEqual(code, 0)
        self.assertTrue(payload["gate_passed"])

    def test_gate_fails_on_unmet_threshold(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["--dataset", DATASET, "--k", "3", "--min-groundedness", "0.99"])
        payload = json.loads(buf.getvalue())
        self.assertEqual(code, 1)
        self.assertFalse(payload["gate_passed"])
        self.assertTrue(any("groundedness" in f for f in payload["failures"]))


if __name__ == "__main__":
    unittest.main()
