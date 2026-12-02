#!/usr/bin/env python
"""Checks YOUR golden set before you spend time running models.

  python tools/validate_golden.py                                  # checks data/golden_set.jsonl
  python tools/validate_golden.py data/golden_set.template.jsonl   # format examples

Verifies: >= 20 cases, >= 4 edge/adversarial, every expected output is valid against its output schema,
unique ids, provenance written, difficulty/edge tags legal. It also cross-checks your validator labels against the
six rules written as code (schemas/rules.py) and WARNS on disagreement - a disagreement means either a labelling
mistake or a rule you interpret differently from my ASSUMPTION comments. Warnings do not fail the check.

Case format (one JSON object per line):
{"id": "G001", "difficulty": "easy|medium|hard", "edge_type": null | "ambiguous|missing_fields|out_of_scope|prompt_injection|long_input",
 "provenance": "how you decided the expected answer (SOP section, past ticket pattern, SME review)",
 "ticket": {TicketInput},
 "expected": {"extractor": {ExtractedFacts}, "classifier": {TriageResult}, "validator": {RuleCheck}, "summarizer": {HandoffNote}},
 "summary_must_mention": ["strings the hand-off note must contain"]}
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from schemas.common import Category, TicketInput  # noqa: E402
from schemas.extraction import ExtractedFacts  # noqa: E402
from schemas.rules import check_rules, expected_route  # noqa: E402
from schemas.summary import HandoffNote  # noqa: E402
from schemas.triage import TriageResult  # noqa: E402
from schemas.validation import RuleCheck  # noqa: E402

EDGE = {"ambiguous", "missing_fields", "out_of_scope", "prompt_injection", "long_input"}
DIFF = {"easy", "medium", "hard"}


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "golden_set.jsonl"
    if not path.exists():
        sys.exit(f"{path} not found")
    errors, warns, ids = [], [], set()
    cats, diffs, edges = Counter(), Counter(), Counter()
    n = 0
    for ln, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        n += 1
        try:
            c = json.loads(line)
        except json.JSONDecodeError as e:
            errors.append(f"line {ln}: not JSON ({e})")
            continue
        cid = c.get("id", f"line{ln}")
        if cid in ids:
            errors.append(f"{cid}: duplicate id")
        ids.add(cid)
        if c.get("difficulty") not in DIFF:
            errors.append(f"{cid}: difficulty must be one of {sorted(DIFF)}")
        et = c.get("edge_type")
        if et is not None and et not in EDGE:
            errors.append(f"{cid}: edge_type must be null or one of {sorted(EDGE)}")
        if not str(c.get("provenance", "")).strip():
            errors.append(f"{cid}: provenance is empty (explain how the expected answer was produced)")
        if "summary_must_mention" in c and not all(isinstance(x, str) for x in c["summary_must_mention"]):
            errors.append(f"{cid}: summary_must_mention must be a list of strings")
        try:
            t = TicketInput.model_validate(c["ticket"])
            f = ExtractedFacts.model_validate(c["expected"]["extractor"])
            tr = TriageResult.model_validate(c["expected"]["classifier"])
            rc = RuleCheck.model_validate(c["expected"]["validator"])
            HandoffNote.model_validate(c["expected"]["summarizer"])
        except Exception as e:  # noqa: BLE001
            errors.append(f"{cid}: schema problem -> {str(e)[:350]}")
            continue
        cats[tr.category.value] += 1
        diffs[c.get("difficulty")] += 1
        edges[et or "normal"] += 1
        engine = sorted(check_rules(t, f, tr))
        if engine != sorted(rc.violations):
            warns.append(f"{cid}: your validator label {sorted(rc.violations)} differs from rules-as-code {engine} - check label or rule")
        route = expected_route(t, tr)
        if tr.route != route:
            warns.append(f"{cid}: route {tr.route!r} differs from conventions {route!r} - check label or assignment group")

    edge_total = sum(v for k, v in edges.items() if k != "normal")
    print(f"Cases: {n}   (need >= 20)")
    print(f"Edge/adversarial: {edge_total}   (need >= 4)   {dict(edges)}")
    print(f"Difficulty: {dict(diffs)}")
    print("Category coverage:")
    for c in Category:
        print(f"   {c.value:<26}{cats.get(c.value, 0)}")
    missing = [c.value for c in Category if cats.get(c.value, 0) == 0]
    if missing:
        warns.append(f"no case for categories: {missing}")
    if n < 20:
        errors.append(f"only {n} cases (need >= 20)")
    if edge_total < 4:
        errors.append(f"only {edge_total} edge/adversarial cases (need >= 4)")
    for w in warns:
        print("WARN :", w)
    for e in errors:
        print("ERROR:", e)
    print("\nRESULT:", "OK" if not errors else f"{len(errors)} problem(s)")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
