# Part B - Versioned Prompt Registry for Platform Ticket Triage

This project evaluates a four-stage AI workflow for Data Platform Services (DPS) ServiceNow incidents (`INC`) and requests (`RITM`):

```text
Ticket -> ticket_extractor -> ticket_classifier -> rule_validator -> ticket_summarizer
           facts              category, priority,    R1-R6 checks       hand-off note
                              route, escalation,
                              response SLA
```

Each stage uses a versioned prompt, a typed Pydantic schema, and examples. The evaluator compares model outputs with expected outputs in the reviewed golden set.

## Project files

| Path | Purpose |
|---|---|
| `registry\prompts\` | Versioned instructions and few-shot examples for each stage |
| `schemas\` | Input/output models, business rules, and validation |
| `data\golden_set.jsonl` | 20 synthetic tickets with expected outputs for evaluation |
| `data\golden_set.template.jsonl` | Small format examples for testing the evaluation harness |
| `tools\validate_golden.py` | Checks golden-set structure, schemas, and rule/route consistency |
| `eval\evaluate.py` | Runs prompt evaluations and writes metrics and per-case results |
| `eval\results\` | Evaluation summaries and per-case logs |
| `models\config.yaml` | Model endpoints and evaluation settings |

## Setup

Run these commands from the project folder in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Model setup

`qwen3-8b` and `deepseek-r1-distill-qwen-7b` use local Ollama. Confirm availability with `ollama list`; pull a model if needed:

```powershell
ollama pull qwen3:8b
ollama pull deepseek-r1:7b
```

`gpt-oss-20b` is configured to use the Groq API, not local Ollama. Set `GROQ_API_KEY` in your PowerShell environment before evaluating it. Do not put API keys in this repository.

Before reporting results, update the hardware and quantisation fields in `models\config.yaml` with the actual setup. Confirm local model quantisation with `ollama show <model-tag>`.

## Validate and test

Run these before model evaluation:

```powershell
python tools\validate_golden.py
python -m unittest discover -s tests -v
python token_count.py
```

The golden-set validator checks that there are at least 20 cases and 4 edge/adversarial cases, validates expected outputs against schemas, and checks rule and route labels against the project logic. A passing result does not replace human review of expected labels.

## Evaluate models

First smoke-test one case for each model:

```powershell
python eval\evaluate.py --model deepseek-r1-distill-qwen-7b --golden data\golden_set.jsonl --prompts ticket_extractor ticket_classifier rule_validator ticket_summarizer --limit 1
python eval\evaluate.py --model qwen3-8b --golden data\golden_set.jsonl --prompts ticket_extractor ticket_classifier rule_validator ticket_summarizer --limit 1
python eval\evaluate.py --model gpt-oss-20b --golden data\golden_set.jsonl --prompts ticket_extractor ticket_classifier rule_validator ticket_summarizer --limit 1
```

If the smoke tests work, run all 20 cases for each model by omitting `--limit 1`. To evaluate all configured non-mock models in one run:

```powershell
python eval\evaluate.py --model all --prompt-version latest
```

The `all` command includes the Groq-backed model and therefore requires `GROQ_API_KEY`. For a fair comparison, use the same golden set, prompt versions, and evaluation mode for each model. The default mode is `isolated`, which gives each stage the golden expected outputs from upstream stages; `--mode pipeline` instead chains the model's own outputs.

Useful commands:

```powershell
# Harness smoke test; mock results must not be reported as model results
python eval\evaluate.py --model mock-noisy --golden data\golden_set.template.jsonl

# Compare classifier prompt versions
python eval\evaluate.py --model qwen3-8b --prompts ticket_classifier --prompt-version ticket_classifier=1.0.0
python eval\evaluate.py --model qwen3-8b --prompts ticket_classifier --prompt-version ticket_classifier=1.1.0

# Evaluate a model's own outputs through the full pipeline
python eval\evaluate.py --model qwen3-8b --mode pipeline

# Print a rendered prompt without calling a model
python eval\evaluate.py --model qwen3-8b --show-prompt
```

`--limit 1` means one golden ticket. If four prompt stages are selected, the evaluator calls the model once per stage and may make repair calls if an output is invalid.

## Results and metrics

The evaluation writes a summary to `eval\results\summary.csv`, per-case logs under `eval\results\per_case\`, and run records under `eval\results\`.

| Metric | What it reports |
|---|---|
| First-pass validity | Whether the raw model output parses and passes its schema |
| Final validity | Validity after supported JSON repair and one error-guided re-prompt |
| Extractor | Mean field score |
| Classifier | Category accuracy and macro-F1, plus priority and route accuracy |
| Validator | Rule-violation F1 |
| Summarizer | Required-mention/follow-up rubric and ROUGE-L |
| Latency | Per-case p50/p95, including repair calls |
| Tokens and cost | Provider-reported token counts and configured cost; local models have zero API cost |

An invalid final response scores zero for its task metric. Mock-model results test the harness only and must not be presented as model-performance results.

## Business rules and assumptions

The current conventions set response SLAs to P1=1 hour, P2=4 hours, P3=24 hours, and P4=96 hours. They also define routing, category boundaries, priority thresholds, and rules R1-R6. See `schemas\common.py` and `schemas\rules.py`.

Before final submission:

- Confirm with the group or instructor whether an urgent RITM may be raised to P3; this remains an open interpretation in the conventions document.
- Record the actual reviewer and source used in each golden-set case's `provenance`; do not claim a review that did not occur.
- Note that the Pydantic triage schema prevents a P1 result without a non-empty escalation team, so a valid validator input cannot demonstrate an R1 failure. The Python R1 checker also checks for a non-empty team rather than enforcing the exact `Platform Admins` name.
- Fill in actual hardware and quantisation details in `models\config.yaml` before reporting model results.

## AI-use declaration

Copilot in VS Code was used to assist with drafting and revising the versioned prompts, synthetic golden-set examples and expected outputs, validation logic and tests, and project documentation. The author supplied the labelling conventions and reviewed the golden-set labels. The author is responsible for confirming the final labels, resolving documented assumptions, and interpreting and reporting the evaluation results.
