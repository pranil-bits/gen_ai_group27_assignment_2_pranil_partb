"""File-based prompt registry.

    from registry.registry import Registry
    reg = Registry()
    spec = reg.get("ticket_classifier", version="1.1.0", model="qwen3-8b")
    rendered = spec.render({"ticket": {...}, "facts": {...}})      # validated against the input schema
    rendered.messages, rendered.params, rendered.variant

Prompts live in registry/prompts/<id>@<semver>.yaml. A prompt is COMPOSED from separate parts
(system_prompt, instruction, business_rules, few_shots, output contract) joined by a Jinja2 template.
Model-specific behaviour (thinking mode, JSON mode, token limits) lives in `model_variants`.
"""
import copy
import importlib
import json
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional

import yaml
from jinja2 import Environment, StrictUndefined

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

REQUIRED_FIELDS = ["id", "version", "owner", "description", "task_type", "input_schema", "output_schema",
                   "template", "model_variants", "default_params", "changelog", "created_at", "components", "stage"]

_JINJA = Environment(undefined=StrictUndefined, trim_blocks=True, lstrip_blocks=True, autoescape=False)


def semver_key(v: str):
    return tuple(int(x) for x in str(v).split("."))


def _import(path: str):
    module, _, name = path.rpartition(".")
    return getattr(importlib.import_module(module), name)


@dataclass
class RenderedPrompt:
    messages: list
    params: dict
    variant: dict
    input_obj: object = None


@dataclass
class PromptSpec:
    data: dict
    path: Path
    model: Optional[str] = None            # model key the spec is resolved for (None = defaults)

    # ---- metadata ----
    @property
    def id(self): return self.data["id"]
    @property
    def version(self): return str(self.data["version"])
    @property
    def stage(self): return self.data["stage"]

    # ---- model resolution ----
    @property
    def variant(self) -> dict:
        return copy.deepcopy((self.data.get("model_variants") or {}).get(self.model, {}) or {})

    @property
    def params(self) -> dict:
        p = dict(self.data.get("default_params") or {})
        p.update(self.variant.get("params", {}) or {})
        return p

    # ---- schemas ----
    @property
    def input_model(self): return _import(self.data["input_schema"])
    @property
    def output_model(self): return _import(self.data["output_schema"])

    # ---- rendering ----
    def _context(self, input_json: str, output_schema_text: str) -> dict:
        ctx = dict(self.data.get("components") or {})
        ctx["input_json"] = input_json
        ctx["output_json_schema"] = output_schema_text
        return ctx

    def render(self, input_data) -> RenderedPrompt:
        in_model = self.input_model
        obj = input_data if isinstance(input_data, in_model) else in_model.model_validate(input_data)  # typed inputs
        schema_text = json.dumps(self.output_model.model_json_schema(), indent=2)
        text = _JINJA.from_string(self.data["template"]).render(**self._context(obj.model_dump_json(indent=2), schema_text))
        return RenderedPrompt(messages=[{"role": "user", "content": text}], params=self.params,
                              variant=self.variant, input_obj=obj)

    def render_static(self, output_schema_text: Optional[str] = None) -> str:
        """Prompt text with a placeholder instead of a real ticket (used to count the prompt's own tokens)."""
        if output_schema_text is None:
            output_schema_text = json.dumps(self.output_model.model_json_schema(), indent=2)
        return _JINJA.from_string(self.data["template"]).render(**self._context("<TICKET INPUT JSON>", output_schema_text))


class Registry:
    def __init__(self, prompts_dir: Optional[Path] = None):
        self.dir = Path(prompts_dir) if prompts_dir else ROOT / "registry" / "prompts"
        self._specs: dict[str, dict[str, PromptSpec]] = {}
        self.reload()

    def reload(self):
        self._specs = {}
        for p in sorted(self.dir.glob("*.yaml")):
            data = yaml.safe_load(p.read_text(encoding="utf-8"))
            missing = [f for f in REQUIRED_FIELDS if f not in data]
            if missing:
                raise ValueError(f"{p.name}: missing required fields {missing}")
            spec = PromptSpec(data=data, path=p)
            if f"{spec.id}@{spec.version}" != p.stem:
                raise ValueError(f"{p.name}: file name must be <id>@<version>.yaml")
            versions = self._specs.setdefault(spec.id, {})
            if spec.version in versions:
                raise ValueError(f"duplicate {spec.id}@{spec.version}")
            versions[spec.version] = spec

    def list(self):
        """[(id, [versions sorted oldest->newest])]"""
        return [(i, sorted(v, key=semver_key)) for i, v in sorted(self._specs.items())]

    def ids_for_stage(self, stage: str):
        return [i for i, v in sorted(self._specs.items()) if next(iter(v.values())).stage == stage]

    def latest_version(self, prompt_id: str) -> str:
        return max(self._specs[prompt_id], key=semver_key)

    def get(self, prompt_id: str, version: str = "latest", model: Optional[str] = None) -> PromptSpec:
        if prompt_id not in self._specs:
            raise KeyError(f"unknown prompt id {prompt_id!r}; known: {sorted(self._specs)}")
        v = self.latest_version(prompt_id) if version in (None, "latest") else version
        if v not in self._specs[prompt_id]:
            raise KeyError(f"{prompt_id} has no version {v!r}; available: {sorted(self._specs[prompt_id], key=semver_key)}")
        return replace(self._specs[prompt_id][v], model=model)

    def render(self, prompt_id: str, input_data, version: str = "latest", model: Optional[str] = None) -> RenderedPrompt:
        return self.get(prompt_id, version, model).render(input_data)
