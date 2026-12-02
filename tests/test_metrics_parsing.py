import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
import metrics  # noqa: E402
import parsing  # noqa: E402


class TestParsing(unittest.TestCase):
    def test_strip_think(self):
        self.assertEqual(parsing.strip_think('<think>hmm</think>{"a":1}'), '{"a":1}')
        self.assertEqual(parsing.strip_think('{"a":1}<think>unclosed'), '{"a":1}')

    def test_repair_fences_and_commas(self):
        self.assertEqual(parsing.repair_json('```json\n{"a": 1, "b": [1,2,],}\n```'), '{"a": 1, "b": [1,2]}')
        self.assertEqual(parsing.repair_json('Sure! {"a": {"b": "}"}} thanks'), '{"a": {"b": "}"}}')
        self.assertIsNone(parsing.repair_json("no json here"))
        self.assertIsNone(parsing.repair_json('{"a": 1'))

    def test_categorize(self):
        self.assertEqual(parsing.categorize_errors([{"type": "json_invalid"}]), "json_parse")
        self.assertEqual(parsing.categorize_errors([{"type": "value_error"}]), "business_rule")
        self.assertEqual(parsing.categorize_errors([{"type": "missing"}]), "missing_field")
        self.assertEqual(parsing.categorize_errors([{"type": "extra_forbidden"}]), "hallucinated_field")
        self.assertEqual(parsing.categorize_errors([{"type": "literal_error"}]), "bad_enum")
        self.assertEqual(parsing.categorize_errors([{"type": "string_too_short"}]), "constraint")


class TestMetrics(unittest.TestCase):
    def test_percentile(self):
        self.assertAlmostEqual(metrics.percentile([1, 2, 3, 4, 5], 50), 3)
        self.assertAlmostEqual(metrics.percentile([1, 2, 3, 4, 5], 95), 4.8)
        self.assertEqual(metrics.percentile([], 95), 0.0)

    def test_set_f1(self):
        self.assertEqual(metrics.set_f1([], []), 1.0)
        self.assertEqual(metrics.set_f1(["R3"], ["R3"]), 1.0)
        self.assertEqual(metrics.set_f1(["R1"], ["R3"]), 0.0)
        self.assertAlmostEqual(metrics.set_f1(["R1", "R3"], ["R3"]), 2 / 3)

    def test_macro_f1(self):
        self.assertEqual(metrics.macro_f1(["a", "b"], ["a", "b"]), 1.0)
        self.assertAlmostEqual(metrics.macro_f1(["a", "a", "b"], ["a", "b", "b"]), (2 / 3 + 2 / 3) / 2)

    def test_classifier_scores_and_aggregate(self):
        gold = dict(category="cost_query", priority="P2", route="data_platform_services", escalation_team=None)
        pred = dict(gold)
        pred["priority"] = "P1"
        sc = metrics.case_scores("classifier", pred, gold)
        self.assertEqual((sc["category_ok"], sc["priority_ok"]), (1.0, 0.0))
        self.assertEqual(metrics.case_scores("classifier", None, gold)["task_score"], 0.0)
        name, val, extras = metrics.aggregate("classifier", [dict(scores=sc, pred=pred, gold=gold)])
        self.assertEqual((name, val), ("category_accuracy", 1.0))
        self.assertIn("priority_macro_f1", extras)

    def test_extractor_scores(self):
        gold = dict(approver="A. Kumar", data_owner=None, domain=None, activity=None, ledger=None, service_account=None,
                    change_number=None, architecture_guild_approval="not_mentioned", environment="dev",
                    objects=dict(warehouses=[], databases_schemas=["S.R"], roles=[], azure_resources=[]),
                    error_message=None, requested_action="Grant read access")
        self.assertEqual(metrics.case_scores("extractor", gold, gold)["task_score"], 1.0)
        bad = dict(gold, approver="Someone Else")
        self.assertLess(metrics.case_scores("extractor", bad, gold)["task_score"], 1.0)

    def test_validator_and_summary(self):
        g = dict(violations=["R3"], overall="fail")
        self.assertEqual(metrics.case_scores("validator", dict(violations=["R3"], overall="fail"), g)["violations_exact"], 1.0)
        note = dict(headline="Credit spike", summary="ledger missing for ANALYTICS_WH", next_steps=["ask ledger"],
                    missing_info=["ledger"], needs_followup=True)
        sc = metrics.case_scores("summarizer", note, note, {"must_mention": ["ledger", "analytics_wh"]})
        self.assertEqual((sc["rubric"], sc["followup_ok"], sc["task_score"]), (1.0, 1.0, 1.0))
        self.assertAlmostEqual(sc["rouge_l"], 1.0)


if __name__ == "__main__":
    unittest.main()
