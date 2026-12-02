"""Output parsing helpers (no pydantic import here, so they are easy to unit-test)."""
import re


def strip_think(text: str) -> str:
    """Remove reasoning blocks (<think>...</think>) that DeepSeek-R1 style models print. An unclosed <think> drops the rest."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I)
    text = re.sub(r"<think>.*$", "", text, flags=re.S | re.I)
    return text.strip()


def has_think_leak(raw: str) -> bool:
    return bool(re.search(r"</?think>", raw, flags=re.I))


def repair_json(text: str):
    """Cheap, deterministic JSON repair: drop code fences, cut to the first balanced {...}, remove trailing commas.
    Returns the candidate string or None. This is the *repair* stage - reported separately from first-pass validity."""
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*", "", t, flags=re.I)
    t = re.sub(r"\s*```\s*$", "", t)
    start = t.find("{")
    if start == -1:
        return None
    depth, in_str, esc, end = 0, False, False, None
    for i in range(start, len(t)):
        ch = t[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = i
                break
    if end is None:
        return None
    cand = t[start:end + 1]
    return re.sub(r",\s*([}\]])", r"\1", cand)


def categorize_errors(errors: list) -> str:
    """Map pydantic ValidationError.errors() to one failure category used in the error analysis."""
    types = [e.get("type", "") for e in errors]
    if any(t == "json_invalid" for t in types):
        return "json_parse"
    if any(t in ("model_type", "dict_type") for t in types):
        return "wrong_shape"
    if any(t == "value_error" for t in types):
        return "business_rule"          # raised by a model_validator (R1, SLA, overall/violations, follow-up ...)
    if any(t == "missing" for t in types):
        return "missing_field"
    if any(t == "extra_forbidden" for t in types):
        return "hallucinated_field"
    if any(t in ("enum", "literal_error") for t in types):
        return "bad_enum"
    return "constraint"                 # length, range, pattern ...
