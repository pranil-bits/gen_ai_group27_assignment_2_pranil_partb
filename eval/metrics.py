"""Task metrics per stage + latency percentiles. Pure Python (no sklearn)."""
import re
from collections import Counter


def percentile(values, q):
    """q in [0,100], linear interpolation."""
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * q / 100.0
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def _n(x):
    return None if x is None else re.sub(r"\s+", " ", str(x)).strip().lower()


def set_f1(pred, gold):
    p, g = {_n(x) for x in (pred or [])}, {_n(x) for x in (gold or [])}
    if not p and not g:
        return 1.0
    tp = len(p & g)
    if tp == 0:
        return 0.0
    prec, rec = tp / len(p), tp / len(g)
    return 2 * prec * rec / (prec + rec)


def token_f1(pred, gold):
    if pred is None and gold is None:
        return 1.0
    if pred is None or gold is None:
        return 0.0
    p, g = Counter(_n(pred).split()), Counter(_n(gold).split())
    common = sum((p & g).values())
    if common == 0:
        return 0.0
    prec, rec = common / sum(p.values()), common / sum(g.values())
    return 2 * prec * rec / (prec + rec)


def rouge_l(pred: str, gold: str):
    a, b = _n(pred).split(), _n(gold).split()
    if not a or not b:
        return 0.0
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            dp[i][j] = dp[i - 1][j - 1] + 1 if a[i - 1] == b[j - 1] else max(dp[i - 1][j], dp[i][j - 1])
    lcs = dp[-1][-1]
    if lcs == 0:
        return 0.0
    p, r = lcs / len(a), lcs / len(b)
    return 2 * p * r / (p + r)


def accuracy(y_true, y_pred):
    return sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true) if y_true else 0.0


def macro_f1(y_true, y_pred):
    labels = sorted(set(y_true) | set(y_pred))
    if not labels:
        return 0.0
    scores = []
    for lab in labels:
        tp = sum(t == lab and p == lab for t, p in zip(y_true, y_pred))
        fp = sum(t != lab and p == lab for t, p in zip(y_true, y_pred))
        fn = sum(t == lab and p != lab for t, p in zip(y_true, y_pred))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        scores.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return sum(scores) / len(scores)


def _get(d, path):
    for k in path.split("."):
        d = None if d is None else d.get(k)
    return d


SCALARS = ["approver", "data_owner", "domain", "activity", "ledger", "service_account", "change_number",
           "architecture_guild_approval", "environment"]
LISTS = ["objects.warehouses", "objects.databases_schemas", "objects.roles", "objects.azure_resources"]
FREE_TEXT = ["error_message", "requested_action"]


def case_scores(stage, pred, gold, extra=None):
    """pred/gold are plain dicts (model_dump of the output model). pred may be None (invalid output -> all zeros)."""
    extra = extra or {}
    if stage == "extractor":
        names = SCALARS + LISTS + FREE_TEXT
        if pred is None:
            return {**{f"f_{n}": 0.0 for n in names}, "task_score": 0.0}
        sc = {}
        for n in SCALARS:
            sc[f"f_{n}"] = float(_n(_get(pred, n)) == _n(_get(gold, n)))
        for n in LISTS:
            sc[f"f_{n}"] = set_f1(_get(pred, n), _get(gold, n))
        for n in FREE_TEXT:
            sc[f"f_{n}"] = token_f1(_get(pred, n), _get(gold, n))
        sc["task_score"] = sum(sc.values()) / len(sc)
        return sc
    if stage == "classifier":
        if pred is None:
            return dict(category_ok=0.0, priority_ok=0.0, route_ok=0.0, escalation_ok=0.0, task_score=0.0)
        sc = dict(category_ok=float(pred["category"] == gold["category"]),
                  priority_ok=float(pred["priority"] == gold["priority"]),
                  route_ok=float(pred["route"] == gold["route"]),
                  escalation_ok=float(bool(pred.get("escalation_team")) == bool(gold.get("escalation_team"))))
        sc["task_score"] = sc["category_ok"]          # headline metric = category accuracy (macro-F1 added in aggregate)
        return sc
    if stage == "validator":
        if pred is None:
            return dict(violations_exact=0.0, violations_f1=0.0, overall_ok=0.0, task_score=0.0)
        sc = dict(violations_exact=float(set(pred["violations"]) == set(gold["violations"])),
                  violations_f1=set_f1(pred["violations"], gold["violations"]),
                  overall_ok=float(pred["overall"] == gold["overall"]))
        sc["task_score"] = sc["violations_f1"]
        return sc
    if stage == "summarizer":
        if pred is None:
            return dict(rubric=0.0, followup_ok=0.0, rouge_l=0.0, task_score=0.0)
        text = " ".join([pred["headline"], pred["summary"], *pred["next_steps"], *pred["missing_info"]]).lower()
        must = [m.lower() for m in extra.get("must_mention", [])]
        rubric = sum(m in text for m in must) / len(must) if must else 1.0
        followup = float(pred["needs_followup"] == gold["needs_followup"])
        r = rouge_l(pred["headline"] + " " + pred["summary"], gold["headline"] + " " + gold["summary"])
        return dict(rubric=rubric, followup_ok=followup, rouge_l=r, task_score=(rubric + followup) / 2)
    raise ValueError(stage)


def aggregate(stage, rows):
    """rows: list of dicts with 'scores' (case_scores), 'pred', 'gold'. Returns (main_name, main_value, extras)."""
    n = len(rows)
    keys = sorted({k for r in rows for k in r["scores"]})
    means = {k: sum(r["scores"].get(k, 0.0) for r in rows) / n for k in keys}
    if stage == "classifier":
        yt = [r["gold"]["category"] for r in rows]
        yp = [(r["pred"] or {}).get("category", "__invalid__") for r in rows]
        means["category_macro_f1"] = macro_f1(yt, yp)
        yt = [r["gold"]["priority"] for r in rows]
        yp = [(r["pred"] or {}).get("priority", "__invalid__") for r in rows]
        means["priority_macro_f1"] = macro_f1(yt, yp)
        return "category_accuracy", means["category_ok"], means
    if stage == "extractor":
        return "mean_field_score", means["task_score"], means
    if stage == "validator":
        return "violations_f1", means["violations_f1"], means
    if stage == "summarizer":
        return "summary_score", means["task_score"], means
    raise ValueError(stage)
