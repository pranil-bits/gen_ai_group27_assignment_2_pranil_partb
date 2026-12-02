#!/usr/bin/env python
"""Run registry prompts on the golden set with one model and write per-case logs + a summary row.

Examples (run from the repo root):
  python eval/evaluate.py --model mock --golden data/golden_set.template.jsonl      # harness smoke test
  python eval/evaluate.py --model qwen3-8b --prompt-version latest
  python eval/evaluate.py --model all --prompt-version latest                       # every real model in models/config.yaml
  python eval/evaluate.py --model qwen3-8b --prompts ticket_classifier --prompt-version ticket_classifier=1.0.0
  python eval/evaluate.py --model qwen3-8b --prompts ticket_classifier --prompt-version ticket_classifier=1.1.0   # v1 vs v2

Validity is reported in three layers (never hidden):
  valid_first_pass         raw output (think-tags stripped) parses and validates as-is
  valid_after_json_repair  + fences/trailing commas fixed by a deterministic repair
  valid_after_reprompt     + one re-prompt that shows the model its validation error
Task metrics are computed on the final (valid) outputs; an invalid final output scores 0.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import yaml
from pydantic import ValidationError

import metrics
import parsing
from llm_clients import make_client
from registry.registry import Registry

STAGES = ["extractor", "classifier", "validator", "summarizer"]
NEEDS = {"extractor": [], "classifier": ["extractor"], "validator": ["extractor", "classifier"],
         "summarizer": ["extractor", "classifier", "validator"]}
RESULTS = ROOT / "eval" / "results"


# ------------------------------------------------------------------ helpers
def parse_versions(s):
    vm = {}
    for tok in [t.strip() for t in (s or "latest").split(",") if t.strip()]:
        if "=" in tok:
            k, v = tok.split("=", 1)
            vm[k.strip()] = v.strip()
        else:
            vm["*"] = tok
    return vm


def load_golden(path):
    p = Path(path)
    if not p.exists():
        sys.exit(f"Golden set not found: {p}\nCreate data/golden_set.jsonl (see data/golden_set.template.jsonl and README).")
    cases = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not cases:
        sys.exit(f"{p} is empty")
    return cases


def short_err(e: ValidationError):
    return "; ".join(f"{'.'.join(str(x) for x in err['loc'])}: {err['msg']}" for err in e.errors()[:3])[:300]


def try_validate(text, out_model):
    try:
        return out_model.model_validate_json(text), "", ""
    except ValidationError as e:
        return None, parsing.categorize_errors(e.errors()), short_err(e)
    except Exception as e:  # noqa: BLE001
        return None, "other", str(e)[:200]


def run_one(client, spec, inp, gold_obj, idx, repair):
    """One golden case through one prompt. Returns a record dict (see keys below)."""
    rec = dict(first_pass_ok=False, json_repair_ok=False, reprompt_ok=False, final_ok=False, error_category="",
               error="", think_leak=False, tokens_in=0, tokens_out=0, latency_s=0.0, raw="", obj=None)
    try:
        rendered = spec.render(inp)
    except Exception as e:  # noqa: BLE001  (bad golden input or schema mismatch)
        rec.update(error_category="input_invalid", error=str(e)[:300])
        return rec
    out_model = spec.output_model
    ctx = {"gold_json": gold_obj.model_dump_json(), "case_index": idx}

    def call(messages):
        r = client.chat(messages, rendered.params, rendered.variant, ctx)
        rec["tokens_in"] += r.tokens_in
        rec["tokens_out"] += r.tokens_out
        rec["latency_s"] += r.latency
        return r.text

    try:
        raw = call(rendered.messages)
    except Exception as e:  # noqa: BLE001
        rec.update(error_category="call_failed", error=f"{type(e).__name__}: {e}"[:300])
        return rec
    rec["raw"] = raw
    rec["think_leak"] = parsing.has_think_leak(raw)
    text = parsing.strip_think(raw)

    obj, cat, err = try_validate(text, out_model)
    if obj is not None:
        rec.update(first_pass_ok=True, final_ok=True, obj=obj)
        return rec
    rec.update(error_category=cat, error=err)            # keeps the FIRST-pass failure category for the error analysis

    if repair:
        cand = parsing.repair_json(text)
        if cand and cand != text:
            obj, _, _ = try_validate(cand, out_model)
            if obj is not None:
                rec.update(json_repair_ok=True, final_ok=True, obj=obj)
                return rec
        msg = f"Your previous reply was not valid ({err[:200]}). Reply again with ONLY the corrected JSON object."
        try:
            text2 = parsing.strip_think(call(rendered.messages + [{"role": "assistant", "content": text[:3000]},
                                                                  {"role": "user", "content": msg}]))
        except Exception as e:  # noqa: BLE001
            rec["error"] += f" | reprompt call failed: {e}"[:300]
            return rec
        obj, _, _ = try_validate(text2, out_model)
        if obj is None:
            cand2 = parsing.repair_json(text2)
            if cand2:
                obj, _, _ = try_validate(cand2, out_model)
        if obj is not None:
            rec.update(reprompt_ok=True, final_ok=True, obj=obj)
    return rec


# ------------------------------------------------------------------ main run
def run_model(model_key, mcfg, registry, versions, golden, mode, only_ids, repair, show_prompt):
    client = make_client(mcfg)
    golds = []
    for i, case in enumerate(golden):
        g = {}
        for st in STAGES:
            pid0 = registry.ids_for_stage(st)[0]
            try:
                g[st] = registry.get(pid0).output_model.model_validate(case["expected"][st])
            except Exception as e:  # noqa: BLE001
                sys.exit(f"Golden case {case.get('id', i)}: expected.{st} is invalid: {str(e)[:300]}\n"
                         f"Run: python tools/validate_golden.py")
        golds.append(g)

    chain = [dict() for _ in golden]            # predicted upstream objects (pipeline mode)
    summary_rows, printed = [], []
    for stage in STAGES:
        for pid in registry.ids_for_stage(stage):
            if only_ids and pid not in only_ids:
                continue
            ver = versions.get(pid, versions.get("*", "latest"))
            spec = registry.get(pid, ver, model_key)
            rows, recs = [], []
            for idx, case in enumerate(golden):
                up = {s: (chain[idx][s] if (mode == "pipeline" and s in chain[idx]) else golds[idx][s]) for s in STAGES}
                if any(up[s] is None for s in NEEDS[stage]):
                    rec = dict(first_pass_ok=False, json_repair_ok=False, reprompt_ok=False, final_ok=False,
                               error_category="upstream_failed", error="", think_leak=False, tokens_in=0,
                               tokens_out=0, latency_s=0.0, raw="", obj=None)
                else:
                    inp = {"ticket": case["ticket"]}
                    for s in NEEDS[stage]:
                        key = {"extractor": "facts", "classifier": "triage", "validator": "rule_check"}[s]
                        inp[key] = up[s].model_dump(mode="json")
                    if show_prompt:
                        print(f"\n===== {pid}@{spec.version} (case {case.get('id', idx)}) =====")
                        print(spec.render(inp).messages[0]["content"])
                        break
                    rec = run_one(client, spec, inp, golds[idx][stage], idx, repair)
                pred = rec["obj"].model_dump(mode="json") if rec["obj"] is not None else None
                gold = golds[idx][stage].model_dump(mode="json")
                extra = {"must_mention": case.get("summary_must_mention", [])}
                scores = metrics.case_scores(stage, pred, gold, extra)
                chain[idx][stage] = rec["obj"] if mode == "pipeline" else None
                recs.append(rec)
                rows.append(dict(scores=scores, pred=pred, gold=gold, case=case, rec=rec))
            if show_prompt:
                continue

            n = len(rows)
            first = sum(r["rec"]["first_pass_ok"] for r in rows) / n
            after_json = sum(r["rec"]["first_pass_ok"] or r["rec"]["json_repair_ok"] for r in rows) / n
            final = sum(r["rec"]["final_ok"] for r in rows) / n
            lat = [r["rec"]["latency_s"] for r in rows if r["rec"]["error_category"] not in ("upstream_failed", "call_failed")]
            tin = sum(r["rec"]["tokens_in"] for r in rows)
            tout = sum(r["rec"]["tokens_out"] for r in rows)
            price = mcfg.get("price_per_1m_tokens", {}) or {}
            cost = (tin * price.get("input", 0.0) + tout * price.get("output", 0.0)) / 1e6
            main_name, main_val, extras = metrics.aggregate(stage, rows)
            summary_rows.append(dict(
                model=model_key, provider=mcfg["provider"], prompt_id=pid, version=spec.version, mode=mode, n=n,
                valid_first_pass=round(first, 4), valid_after_json_repair=round(after_json, 4),
                valid_after_reprompt=round(final, 4), main_metric=main_name, main_metric_value=round(main_val, 4),
                extra_metrics=json.dumps({k: round(v, 4) for k, v in extras.items()}),
                latency_p50_s=round(metrics.percentile(lat, 50), 3), latency_p95_s=round(metrics.percentile(lat, 95), 3),
                avg_tokens_in=round(tin / n, 1), avg_tokens_out=round(tout / n, 1), est_cost_usd=round(cost, 6),
                think_leak_cases=sum(r["rec"]["think_leak"] for r in rows),
                business_rule_failures_first_pass=sum(r["rec"]["error_category"] == "business_rule" for r in rows)))
            write_per_case(model_key, pid, spec.version, mode, rows)
            printed.append((stage, pid, spec.version, n, first, final, main_name, main_val,
                            metrics.percentile(lat, 50), metrics.percentile(lat, 95)))
    return summary_rows, printed


def write_per_case(model_key, pid, ver, mode, rows):
    d = RESULTS / "per_case"
    d.mkdir(parents=True, exist_ok=True)
    score_keys = sorted({k for r in rows for k in r["scores"]})
    fields = ["case_id", "difficulty", "edge_type", "first_pass_ok", "json_repair_ok", "reprompt_ok", "final_ok",
              "error_category", "error", "think_leak", "latency_s", "tokens_in", "tokens_out"] + score_keys + ["raw_output"]
    with open(d / f"{model_key}__{pid}__{ver}__{mode}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            rec, c = r["rec"], r["case"]
            w.writerow(dict(case_id=c.get("id"), difficulty=c.get("difficulty"), edge_type=c.get("edge_type"),
                            first_pass_ok=rec["first_pass_ok"], json_repair_ok=rec["json_repair_ok"],
                            reprompt_ok=rec["reprompt_ok"], final_ok=rec["final_ok"], error_category=rec["error_category"],
                            error=rec["error"], think_leak=rec["think_leak"], latency_s=round(rec["latency_s"], 3),
                            tokens_in=rec["tokens_in"], tokens_out=rec["tokens_out"],
                            raw_output=rec["raw"][:2000].replace("\n", "\\n"),
                            **{k: round(r["scores"].get(k, 0.0), 4) for k in score_keys}))


def update_summary(new_rows):
    path = RESULTS / "summary.csv"
    existing = list(csv.DictReader(open(path, encoding="utf-8"))) if path.exists() else []
    keys = {(r["model"], r["prompt_id"], r["version"], r["mode"]) for r in new_rows}
    kept = [r for r in existing if (r["model"], r["prompt_id"], r["version"], r["mode"]) not in keys]
    allrows = kept + [{k: str(v) for k, v in r.items()} for r in new_rows]
    fields = list(new_rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(allrows)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="key from models/config.yaml, or 'all' (every non-mock model)")
    ap.add_argument("--prompt-version", default="latest", help="'latest', '1.0.0', or per prompt: ticket_classifier=1.0.0,ticket_extractor=1.0.0")
    ap.add_argument("--prompts", nargs="*", help="only these prompt ids (default: all)")
    ap.add_argument("--golden", default=str(ROOT / "data" / "golden_set.jsonl"))
    ap.add_argument("--mode", choices=["isolated", "pipeline"], default="isolated",
                    help="isolated: each prompt gets GOLD upstream outputs; pipeline: chains the model's own outputs")
    ap.add_argument("--limit", type=int, help="only the first N cases (for quick tests)")
    ap.add_argument("--no-repair", action="store_true", help="disable JSON repair and re-prompt (first pass only)")
    ap.add_argument("--show-prompt", action="store_true", help="print the rendered prompt for the first case and exit (no model call)")
    a = ap.parse_args()

    cfg = yaml.safe_load((ROOT / "models" / "config.yaml").read_text(encoding="utf-8"))["models"]
    models = [k for k, v in cfg.items() if v["provider"] != "mock"] if a.model == "all" else [a.model]
    for m in models:
        if m not in cfg:
            sys.exit(f"unknown model {m!r}; available: {sorted(cfg)}")

    RESULTS.mkdir(parents=True, exist_ok=True)
    registry = Registry()
    golden = load_golden(a.golden)
    if a.limit:
        golden = golden[: a.limit]
    versions = parse_versions(a.prompt_version)
    print(f"Golden cases: {len(golden)} | mode: {a.mode} | versions: {versions} | repair: {not a.no_repair}")

    all_rows = []
    for m in models:
        if cfg[m]["provider"] == "mock":
            print("\n*** MOCK model: harness smoke test only. Do NOT report these numbers. ***")
        print(f"\n=== {m} ({cfg[m].get('model', cfg[m]['provider'])}) ===")
        t0 = time.time()
        rows, printed = run_model(m, cfg[m], registry, versions, golden, a.mode, set(a.prompts or []), not a.no_repair, a.show_prompt)
        if a.show_prompt:
            return
        all_rows += rows
        print(f"{'stage':<11}{'prompt':<20}{'ver':<8}{'n':>3} {'1st-pass':>9} {'final':>7}  {'metric':<22}{'value':>5}{'p50 s':>8}{'p95 s':>7}")
        for st, pid, ver, n, f1, f2, mn, mv, p50, p95 in printed:
            print(f"{st:<11}{pid:<20}{ver:<8}{n:>3} {f1:>9.2f} {f2:>7.2f}  {mn:<22}{mv:>5.2f}{p50:>8.2f}{p95:>7.2f}")
        with open(RESULTS / "runs.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(dict(model=m, provider=cfg[m]["provider"], model_tag=cfg[m].get("model"),
                                    quantisation=cfg[m].get("quantisation"), hardware=cfg[m].get("hardware"),
                                    versions=versions, mode=a.mode, cases=len(golden), seconds=round(time.time() - t0, 1),
                                    finished=time.strftime("%Y-%m-%d %H:%M:%S"))) + "\n")
    if all_rows:
        RESULTS.mkdir(parents=True, exist_ok=True)
        print("\nSummary written to", update_summary(all_rows))


if __name__ == "__main__":
    main()
