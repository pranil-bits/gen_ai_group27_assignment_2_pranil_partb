"""Model clients. Providers: ollama (local), openai_compat (hosted open-weight endpoints), mock (smoke test only)."""
import json
import os
import time
from dataclasses import dataclass


@dataclass
class Resp:
    text: str
    tokens_in: int
    tokens_out: int
    latency: float


class OllamaClient:
    """Local inference through Ollama's /api/chat."""
    def __init__(self, cfg):
        import requests
        self.requests = requests
        self.base = cfg.get("base_url", "http://localhost:11434").rstrip("/")
        self.model = cfg["model"]
        self.timeout = cfg.get("timeout", 900)

    def chat(self, messages, params, variant, ctx=None):
        opts = {"temperature": params.get("temperature", 0.0), "seed": params.get("seed", 42),
                "num_predict": params.get("max_tokens", 512)}
        for k in ("top_p", "num_ctx"):
            if k in params:
                opts[k] = params[k]
        body = {"model": self.model, "messages": messages, "stream": False, "options": opts}
        if variant.get("json_mode"):
            body["format"] = "json"
        if "think" in variant:
            body["think"] = variant["think"]            # false for qwen3, "low" for gpt-oss (needs a recent Ollama)
        for attempt in range(6):
            t0 = time.perf_counter()
            r = self.requests.post(f"{self.base}/chat/completions", json=body, timeout=self.timeout)
            latency = time.perf_counter() - t0
            if r.status_code != 429:
                break
            time.sleep(float(r.headers.get("retry-after", 5)))
        r.raise_for_status()
        d = r.json()
        return Resp(d.get("message", {}).get("content", "") or "", d.get("prompt_eval_count", 0), d.get("eval_count", 0), latency)


class OpenAICompatClient:
    """Hosted open-weight endpoints with an OpenAI-compatible API (Groq, Together, OpenRouter, Fireworks ...)."""
    def __init__(self, cfg):
        import requests
        self.requests = requests
        self.base = cfg["base_url"].rstrip("/")
        self.model = cfg["model"]
        key_env = cfg.get("api_key_env")
        self.key = os.environ.get(key_env, "") if key_env else ""
        if key_env and not self.key:
            raise RuntimeError(f"Missing API key environment variable: {key_env}")
        self.timeout = cfg.get("timeout", 300)

    def chat(self, messages, params, variant, ctx=None):
        body = {"model": self.model, "messages": messages, "temperature": params.get("temperature", 0.0),
                "max_tokens": params.get("max_tokens", 512), "seed": params.get("seed", 42)}
        if variant.get("json_mode"):
            body["response_format"] = {"type": "json_object"}
        if "reasoning_effort" in variant:
            body["reasoning_effort"] = variant["reasoning_effort"]
        t0 = time.perf_counter()
        headers = {"Authorization": f"Bearer {self.key}"}
        r = self.requests.post(
            f"{self.base}/chat/completions",
            json=body,
            headers=headers,
            timeout=self.timeout,
        )
        latency = time.perf_counter() - t0
        r.raise_for_status()
        d = r.json()
        u = d.get("usage", {})
        return Resp(d["choices"][0]["message"].get("content", "") or "", u.get("prompt_tokens", 0), u.get("completion_tokens", 0), latency)


class MockClient:
    """Returns the gold answer (optionally corrupted) to test the harness. NEVER report mock results."""
    def __init__(self, cfg):
        self.noisy = cfg.get("noise", False)
        self.calls = 0

    def chat(self, messages, params, variant, ctx=None):
        self.calls += 1
        gold = (ctx or {}).get("gold_json", "{}")
        idx = (ctx or {}).get("case_index", 0)
        is_reprompt = len(messages) > 1
        text = gold
        if self.noisy and not is_reprompt:
            if idx % 4 == 1:
                text = "```json\n" + gold + "\n```"                  # fixable by JSON repair
            elif idx % 4 == 2:
                text = "<think>reasoning...</think>" + gold         # think-tag leakage, stripped by variant handling
            elif idx % 4 == 3:
                text = "Sure! here is the answer: not json"          # needs a re-prompt
        return Resp(text, 120, 80, 0.01 + 0.001 * idx)


def make_client(cfg):
    p = cfg["provider"]
    if p == "ollama":
        return OllamaClient(cfg)
    if p == "openai_compat":
        return OpenAICompatClient(cfg)
    if p == "mock":
        return MockClient(cfg)
    raise ValueError(f"unknown provider {p}")
