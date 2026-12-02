"""Needs pydantic (pip install -r requirements.txt). Skipped automatically otherwise."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    import pydantic  # noqa: F401
    HAVE = True
except ImportError:
    HAVE = False


@unittest.skipUnless(HAVE, "pydantic not installed")
class TestSchemas(unittest.TestCase):
    def setUp(self):
        from schemas.triage import TriageResult
        from schemas.validation import RuleCheck
        from schemas.summary import HandoffNote
        self.T, self.R, self.H = TriageResult, RuleCheck, HandoffNote
        self.base = dict(category="cost_query", priority="P2", route="data_platform_services", escalation_team=None,
                         response_sla_hours=4, confidence=0.8, rationale="Cost incident on a production warehouse.")

    def test_valid(self):
        self.T.model_validate(self.base)

    def test_p1_requires_escalation(self):
        bad = dict(self.base, priority="P1", response_sla_hours=1)
        with self.assertRaises(Exception):
            self.T.model_validate(bad)
        self.T.model_validate(dict(bad, escalation_team="platform-oncall"))

    def test_sla_matches_priority(self):
        with self.assertRaises(Exception):
            self.T.model_validate(dict(self.base, response_sla_hours=24))

    def test_extra_field_forbidden(self):
        with self.assertRaises(Exception):
            self.T.model_validate(dict(self.base, surprise="x"))

    def test_rulecheck_consistency(self):
        self.R.model_validate(dict(violations=[], overall="pass", explanation="All rules satisfied for this ticket."))
        with self.assertRaises(Exception):
            self.R.model_validate(dict(violations=["R3"], overall="pass", explanation="inconsistent on purpose here"))

    def test_handoff_followup(self):
        base = dict(headline="Needs ledger", summary="x" * 50, next_steps=["ask"], needs_followup=True)
        with self.assertRaises(Exception):
            self.H.model_validate(base)
        self.H.model_validate(dict(base, missing_info=["ledger"]))

    def test_expected_route_convention(self):
        from types import SimpleNamespace
        from schemas.common import Category
        from schemas.rules import expected_route

        dps_ticket = SimpleNamespace(assignment_group="Data Platform Services")
        other_group_ticket = SimpleNamespace(assignment_group="Platform Operations")
        self.assertEqual(expected_route(dps_ticket, SimpleNamespace(category=Category.SNOWFLAKE_ROLE_ACCESS)),
                         "data_platform_services")
        self.assertEqual(expected_route(other_group_ticket, SimpleNamespace(category=Category.SNOWFLAKE_ROLE_ACCESS)),
                         "central_assignment_team")
        self.assertEqual(expected_route(dps_ticket, SimpleNamespace(category=Category.OTHER)),
                         "central_assignment_team")

    def test_template_cases_are_valid_and_match_rules(self):
        from schemas.common import TicketInput
        from schemas.extraction import ExtractedFacts
        from schemas.rules import check_rules
        for line in (ROOT / "data" / "golden_set.template.jsonl").read_text(encoding="utf-8").splitlines():
            c = json.loads(line)
            t = TicketInput.model_validate(c["ticket"])
            f = ExtractedFacts.model_validate(c["expected"]["extractor"])
            tr = self.T.model_validate(c["expected"]["classifier"])
            rc = self.R.model_validate(c["expected"]["validator"])
            self.H.model_validate(c["expected"]["summarizer"])
            self.assertEqual(sorted(check_rules(t, f, tr)), sorted(rc.violations), c["id"])


class TestRegistryFiles(unittest.TestCase):
    """Registry loading/versioning/rendering does not need pydantic when a schema text is supplied."""
    def test_load_and_versions(self):
        from registry.registry import Registry
        reg = Registry()
        ids = dict(reg.list())
        self.assertEqual(set(ids), {"ticket_extractor", "ticket_classifier", "rule_validator", "ticket_summarizer"})
        self.assertEqual(ids["ticket_classifier"], ["1.0.0", "1.1.0"])
        self.assertEqual(reg.latest_version("ticket_classifier"), "1.1.0")
        self.assertEqual(reg.get("ticket_classifier", "1.0.0").version, "1.0.0")
        with self.assertRaises(KeyError):
            reg.get("ticket_classifier", "9.9.9")

    def test_model_variant_resolution(self):
        from registry.registry import Registry
        spec = Registry().get("ticket_classifier", "latest", model="deepseek-r1-distill-qwen-7b")
        self.assertTrue(spec.variant["strip_think_tags"])
        self.assertEqual(spec.params["max_tokens"], 2500)
        self.assertEqual(spec.params["temperature"], 0.0)
        self.assertEqual(Registry().get("ticket_classifier", "latest", model="qwen3-8b").variant["think"], False)

    def test_static_render(self):
        from registry.registry import Registry
        text = Registry().get("ticket_extractor").render_static("{SCHEMA}")
        self.assertIn("<TICKET INPUT JSON>", text)
        self.assertIn("{SCHEMA}", text)


if __name__ == "__main__":
    unittest.main()
