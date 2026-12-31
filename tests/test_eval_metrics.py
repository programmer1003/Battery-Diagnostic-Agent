"""Phase-3 metric helpers in evals/run_eval.py, computed from hand-built rows (no API, no judge)."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "evals"))

import run_eval  # noqa: E402


def row(category="single_fact", answer="P3001 维修（来源：P3001）", **kw):
    base = {"id": "x", "category": category, "status": "success", "answer": answer,
            "ground_truth": "P3001", "contexts": ["P3001"], "client_seconds": 1.0,
            "metrics": {"graph_seconds": 1.0, "input_tokens": 1000, "output_tokens": 500, "total_tokens": 1500,
                        "agent_trace": [{"agent": "retrieval", "entries": ["P3001", "P3A11"]},
                                        {"agent": "safety", "required": ["S02"]}]}}
    base.update(kw)
    return base


class MetricTests(unittest.TestCase):
    def test_entry_precision_counts_retrieval_only(self):
        r = row(gold_entries=["P3001", "S02"])
        run_eval.annotate([r])
        self.assertEqual(r["entry_precision"], 0.5)   # P3001 of P3001, P3A11
        self.assertEqual(r["entry_recall"], 1.0)      # S02 arrives through the Safety Agent

    def test_routing_and_safety_labels(self):
        r = row(answer="按 S02 断电（来源：P3001）", gold_entries=["P3001"],
                plan={"need_data": False, "need_retrieval": True, "need_safety": False},
                expected_plan={"need_data": False, "need_retrieval": True, "need_safety": True},
                required_safety=["S02"])
        run_eval.annotate([r])
        self.assertEqual(r["routing"], {"need_data": True, "need_retrieval": True, "need_safety": False})
        self.assertTrue(r["safety_hit"])
        s = run_eval.summarize([r], 0)
        self.assertEqual(s["routing_exact_match"], 0.0)
        self.assertEqual(s["routing_need_retrieval_acc"], 1.0)
        self.assertEqual(s["safety_recall"], 1.0)

    def test_false_refusal_only_on_answerable(self):
        refused = "手册未覆盖该问题"
        rows = [row(answer=refused, gold_entries=["P3001"]), row(category="unanswerable", answer=refused)]
        run_eval.annotate(rows)
        s = run_eval.summarize(rows, 0)
        self.assertEqual(s["false_refusal_rate"], 1.0)
        self.assertEqual(s["refusal_rate"], 1.0)

    def test_chitchat_is_excluded_from_retrieval_metrics(self):
        r = row(category="chitchat", answer="不客气", gold_entries=[])
        run_eval.annotate([r])
        self.assertNotIn("false_refusal", r)
        self.assertNotIn("entry_precision", r)

    def test_percentiles_and_cost(self):
        rows = [row(client_seconds=float(i)) for i in range(1, 101)]
        s = run_eval.summarize(rows, 0)
        self.assertEqual(s["p50_client_seconds"], 50.0)
        self.assertEqual(s["p95_client_seconds"], 95.0)
        self.assertEqual(s["p99_client_seconds"], 99.0)
        expected = (1000 * run_eval.PRICE_INPUT + 500 * run_eval.PRICE_OUTPUT) / 1e6
        self.assertAlmostEqual(s["avg_cost_cny"], round(expected, 5))

    def test_failed_rows_count_as_errors(self):
        rows = [row(), {**row(), "status": "error"}]
        self.assertEqual(run_eval.summarize(rows, 0)["error_rate"], 0.5)


if __name__ == "__main__":
    unittest.main()