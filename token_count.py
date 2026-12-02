#!/usr/bin/env python
"""Proves the registry size requirement: >= 4,000 tokens in total, no prompt under 500.

Counts each prompt's OWN text (system prompt, instruction, business rules, few-shots, template skeleton and the
output JSON schema) with the Qwen2.5 tokenizer - the ticket itself is not counted. Run:  python token_count.py
Writes eval/results/token_counts.csv and prints a table you can paste into the report.
"""
import csv
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from registry.registry import Registry, semver_key  # noqa: E402

MIN_EACH, MIN_TOTAL = 500, 4000


def get_counter():
    try:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
        return (lambda s: len(tok.encode(s).ids)), "Qwen/Qwen2.5-7B-Instruct (HF tokenizers)", True
    except Exception:
        pass
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
        return (lambda s: len(tok.encode(s))), "Qwen/Qwen2.5-7B-Instruct (transformers)", True
    except Exception:
        pass
    return (lambda s: max(1, round(len(s) / 4))), "APPROXIMATE (chars/4) - install `tokenizers` and get internet access for a reportable count", False


def duplicate_ratio(text):
    lines = [l.strip().lower() for l in text.splitlines() if len(l.strip()) > 25]
    if not lines:
        return 0.0
    return 1 - len(set(lines)) / len(lines)


def schema_text(spec):
    try:
        import json
        return json.dumps(spec.output_model.model_json_schema(), indent=2)
    except Exception as e:  # pydantic missing / schema import problem
        print(f"  ! could not build the output schema for {spec.id} ({e}); counting without it")
        return ""


def main():
    count, tok_name, reportable = get_counter()
    reg = Registry()
    print(f"Tokenizer: {tok_name}\n")
    rows, total_latest, total_all = [], 0, 0
    for pid, versions in reg.list():
        for v in versions:
            spec = reg.get(pid, v)
            comp = spec.data["components"]
            sch = schema_text(spec)
            full = spec.render_static(sch)
            n_full = count(full)
            parts = dict(system=count(comp["system_prompt"]), instruction=count(comp["instruction"]),
                         rules=count(comp["business_rules"]),
                         few_shots=sum(count(e["input"]) + count(e["output"]) for e in comp["few_shots"]),
                         schema=count(sch) if sch else 0)
            todo = full.count("TODO(you)")
            dup = duplicate_ratio(full)
            rows.append(dict(prompt_id=pid, version=v, stage=spec.stage, tokens=n_full, **parts, todo_markers=todo,
                             duplicate_line_ratio=round(dup, 2), input_schema=spec.data["input_schema"],
                             output_schema=spec.data["output_schema"]))
            total_all += n_full
            if v == versions[-1]:
                total_latest += n_full

    print(f"{'prompt':<20}{'ver':<8}{'tokens':>7}{'system':>8}{'instr':>7}{'rules':>7}{'shots':>7}{'schema':>8}{'TODO':>6}{'dup%':>6}")
    for r in rows:
        print(f"{r['prompt_id']:<20}{r['version']:<8}{r['tokens']:>7}{r['system']:>8}{r['instruction']:>7}{r['rules']:>7}"
              f"{r['few_shots']:>7}{r['schema']:>8}{r['todo_markers']:>6}{int(r['duplicate_line_ratio']*100):>6}")
    print(f"\nTotal over the LATEST version of each prompt: {total_latest}  (need >= {MIN_TOTAL})")
    print(f"Total over ALL versions:                      {total_all}")

    problems = []
    latest = {pid: vs[-1] for pid, vs in reg.list()}
    for r in rows:
        if r["version"] == latest[r["prompt_id"]] and r["tokens"] < MIN_EACH:
            problems.append(f"{r['prompt_id']}@{r['version']} has {r['tokens']} tokens (< {MIN_EACH})")
        if r["todo_markers"]:
            problems.append(f"{r['prompt_id']}@{r['version']} still has {r['todo_markers']} TODO(you) placeholder(s)")
        if r["duplicate_line_ratio"] > 0.15:
            problems.append(f"{r['prompt_id']}@{r['version']}: {int(r['duplicate_line_ratio']*100)}% duplicate lines - looks like padding")
    if total_latest < MIN_TOTAL:
        problems.append(f"total {total_latest} < {MIN_TOTAL}")
    if not reportable:
        problems.append("tokenizer is an approximation - rerun with `tokenizers` + internet before quoting numbers")
    print("\nCHECKS:", "all OK" if not problems else "")
    for p in problems:
        print("  -", p)

    out = ROOT / "eval" / "results"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "token_counts.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("\nMarkdown for the report (Prompt inventory):\n")
    print("| Prompt ID | Role | Version(s) | Tokens (Qwen2.5 tokenizer) | Input schema | Output schema |")
    print("|---|---|---|---|---|---|")
    for pid, versions in reg.list():
        rs = [r for r in rows if r["prompt_id"] == pid]
        toks = " / ".join(f"{r['tokens']} (v{r['version']})" for r in rs)
        print(f"| {pid} | {rs[0]['stage']} | {', '.join(versions)} | {toks} | {rs[0]['input_schema']} | {rs[0]['output_schema']} |")
    print(f"| **Total (latest versions)** | | | **{total_latest}** | | |")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
