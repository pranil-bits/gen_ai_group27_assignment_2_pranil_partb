# DPS TriageFlow

## Versioned Prompt Registry with Schema-Validated Evaluation and Model Selection

## Architecture

```mermaid
flowchart LR
    T[ServiceNow ticket<br/>INC or RITM] --> E[Extractor]
    E --> C[Classifier]
    C --> V[Rule validator<br/>R1-R6]
    V --> S[Summarizer]
    S --> H[Human-reviewed<br/>handoff note]

    P[(Versioned prompt<br/>registry)] -. prompts and schemas .-> E
    P -.-> C
    P -.-> V
    P -.-> S
    M[Model adapters<br/>Ollama / OpenRouter / Groq] --> E
    M --> C
    M --> V
    M --> S

    G[(Golden set)] --> X[Evaluation harness]
    X --> M
    X --> R[Parse, repair and<br/>schema validation]
    R --> O[(Summary metrics<br/>and per-case results)]
    S --> R
```

This project evaluates a four-stage AI workflow for Data Platform Services (DPS) ServiceNow incidents (`INC`) and requests (`RITM`). The model proposes structured triage and a hand-off note; a human remains responsible for review and any ticket action.

## Latest evaluation results

The latest saved full runs evaluated 20 synthetic golden cases per stage in **isolated mode**. In isolated mode each stage receives gold upstream outputs, so these results compare stages independently; they are not an end-to-end chained pipeline result. `First/final valid` is the share valid on the initial response and after supported JSON repair plus one error-guided re-prompt. Scores are the evaluator's primary task metrics.

| Model / provider | Stage (prompt version) | Valid first/final | Main score | p50 / p95 latency (s) | Avg tokens in/out per case |
|---|---|---:|---:|---:|---:|
| Qwen3-8B / Ollama | Extractor (1.0.0) | 100% / 100% | Field score 0.9642 | 77.887 / 230.485 | 2,744 / 128 |
| Qwen3-8B / Ollama | Classifier (1.1.0) | 100% / 100% | Accuracy 0.8500 | 50.792 / 59.031 | 2,963 / 69 |
| Qwen3-8B / Ollama | Validator (1.0.0) | 100% / 100% | Violation F1 0.6000 | 42.261 / 60.872 | 2,581 / 66 |
| Qwen3-8B / Ollama | Summarizer (1.0.0) | 100% / 100% | Summary score 0.9250 | 56.462 / 147.637 | 2,502 / 117 |
| DeepSeek V4.1 Flash / OpenRouter | Extractor (1.0.0) | 75% / 95% | Field score 0.9238 | 3.264 / 11.506 | 3,525 / 1,022 |
| DeepSeek V4.1 Flash / OpenRouter | Classifier (1.1.0) | 100% / 100% | Accuracy 0.9500 | 2.954 / 4.529 | 3,086 / 446 |
| DeepSeek V4.1 Flash / OpenRouter | Validator (1.0.0) | 100% / 100% | Violation F1 1.0000 | 3.772 / 4.507 | 2,738 / 691 |
| DeepSeek V4.1 Flash / OpenRouter | Summarizer (1.0.0) | 80% / 100% | Summary score 0.9875 | 5.471 / 13.186 | 3,149 / 1,100 |
| GPT-OSS 20B / Groq | Extractor (1.0.0) | 100% / 100% | Field score 0.9621 | 1.127 / 2.285 | 2,756 / 170 |
| GPT-OSS 20B / Groq | Classifier (1.1.0) | 100% / 100% | Accuracy 0.8500 | 0.975 / 1.465 | 2,978 / 167 |
| GPT-OSS 20B / Groq | Validator (1.0.0) | 100% / 100% | Violation F1 1.0000 | 0.975 / 2.260 | 2,625 / 142 |
| GPT-OSS 20B / Groq | Summarizer (1.0.0) | 90% / 100% | Summary score 0.9875 | 0.846 / 2.177 | 2,783 / 176 |

Across all four stages, the saved runs used:

| Model | Input tokens | Output tokens | Cost status |
|---|---:|---:|---|
| Qwen3-8B | 215,792 | 7,606 | Local inference; no API token charge (electricity not included). |
| DeepSeek V4.1 Flash | 249,945 | 65,170 | **$0.124 actual charge**, as shown on the OpenRouter billing page. The configured zero price is a placeholder and does not reflect this charge. |
| GPT-OSS 20B | 222,850 | 13,093 | Approximately **$0.04260**, estimated using Groq's published rates of $0.17/M input and $0.36/M output tokens; not an account invoice. |

These totals use the latest full-stage results with classifier v1.1.0; the separate v1.0.0 A/B run below is not included.

**Classifier prompt-version A/B test:** GPT-OSS 20B evaluated both versions on the same 20 cases in isolated mode.

| Version | Valid first/final | Category / priority / route accuracy | p50 / p95 (s) | Avg tokens in/out | Estimated cost |
|---|---:|---:|---:|---:|---:|
| 1.0.0 | 90% / 100% | 0.85 / 0.95 / 0.95 | 1.107 / 2.188 | 2,771 / 197 | $0.0108 |
| 1.1.0 | 100% / 100% | 0.85 / 1.00 / 0.95 | 0.975 / 1.465 | 2,978 / 167 | $0.0113 |

On this small test, v1.1 improved first-pass validity and priority accuracy, but not category or route accuracy. Cost is estimated using Groq's published rates, not an account invoice. The case-level results are `eval/results/per_case/gpt-oss-20b__ticket_classifier__1.0.0__isolated.csv` and `eval/results/per_case/gpt-oss-20b__ticket_classifier__1.1.0__isolated.csv`.

These are small, synthetic-set results and should be treated as indicative, not production guarantees. Other notable errors include Qwen validator's 0.60 violation F1 and one DeepSeek extractor case that remained invalid after re-prompting (G012). GPT-OSS summarizer had two first-pass invalid responses, both repaired on re-prompt. See `eval/results/per_case/` for the case-level records and `PartB_Submission_Report.docx` in the parent folder for the detailed report.

## Workflow and architecture

The registry provides each stage's prompt, few-shot examples, model-specific settings, and Pydantic input/output schemas. The evaluation harness renders prompts, calls the configured model adapter, parses and validates outputs, optionally performs JSON repair and one error-guided re-prompt, then writes aggregate and per-case results.

The four stages are:

1. **Extractor** - extracts stated ticket facts without inferring missing values.
2. **Classifier** - assigns category, priority, route, escalation, and response SLA.
3. **Rule validator** - checks the ticket against business rules R1-R6.
4. **Summarizer** - creates a factual hand-off note and carries forward blockers.

## Project files

| Path | Purpose |
|---|---|
| `registry/prompts/` | Versioned instructions and few-shot examples for each stage |
| `registry/registry.py` | Loads, resolves, and renders prompts |
| `schemas/` | Typed input/output models, business rules, and validation |
| `data/golden_set.jsonl` | 20 synthetic tickets with expected outputs |
| `data/golden_set.template.jsonl` | Small format examples for harness smoke tests |
| `tools/validate_golden.py` | Checks golden-set structure, schemas, and rule/route consistency |
| `eval/evaluate.py` | Runs prompt evaluations and writes metrics and per-case results |
| `eval/results/summary.csv` | Aggregate metrics, latency, and token counts |
| `eval/results/per_case/` | Per-case outputs and diagnostic records |
| `models/config.yaml` | Model endpoints and evaluation settings |

## Setup

Run these commands from the project folder in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Model setup

The latest full comparison uses:

- `qwen3-8b` through local Ollama (`qwen3:8b`).
- `deepseek-v4-1-flash` through OpenRouter (`deepseek/deepseek-v4.1-flash`).
- `gpt-oss-20b` through Groq (`openai/gpt-oss-20b`).

Install/start Ollama and pull Qwen if needed:

```powershell
ollama pull qwen3:8b
ollama list
```

Set hosted API keys in the same PowerShell session used to run evaluation. Do not put keys in this repository:

```powershell
$env:OPENROUTER_API_KEY = "your-openrouter-key"
$env:GROQ_API_KEY = "your-groq-key"
```

The evaluation and analysis in this project focus on the three models listed above. Use the explicit commands below to run only those models.

## Validate and test

```powershell
python tools\validate_golden.py
python -m unittest discover -s tests -v
python token_count.py
```

The golden-set validator checks case count, edge/adversarial coverage, expected-output schemas, and consistency of rule and route labels. A passing result does not replace human review of expected labels.

## Reproduce the latest comparison

Run from the project root. Each command evaluates the 20-case golden set using the latest version for each selected prompt. Hosted models require their API key environment variable above.

```powershell
python eval\evaluate.py --model qwen3-8b --golden data\golden_set.jsonl --prompts ticket_extractor ticket_classifier rule_validator ticket_summarizer --mode isolated
python eval\evaluate.py --model deepseek-v4-1-flash --golden data\golden_set.jsonl --prompts ticket_extractor ticket_classifier rule_validator ticket_summarizer --mode isolated
python eval\evaluate.py --model gpt-oss-20b --golden data\golden_set.jsonl --prompts ticket_extractor ticket_classifier rule_validator ticket_summarizer --mode isolated
```

Useful commands:

```powershell
# Harness smoke test only; mock results are not model-performance results
python eval\evaluate.py --model mock-noisy --golden data\golden_set.template.jsonl

# Compare classifier prompt versions on the same model and golden set
python eval\evaluate.py --model gpt-oss-20b --golden data\golden_set.jsonl --prompts ticket_classifier --prompt-version ticket_classifier=1.0.0 --mode isolated
python eval\evaluate.py --model gpt-oss-20b --golden data\golden_set.jsonl --prompts ticket_classifier --prompt-version ticket_classifier=1.1.0 --mode isolated

# Evaluate a model's own outputs through the chained pipeline
python eval\evaluate.py --model qwen3-8b --mode pipeline

# Print a rendered prompt without calling a model
python eval\evaluate.py --model qwen3-8b --show-prompt
```

`--limit 1` means one golden ticket. If four prompt stages are selected, the evaluator calls the model once per stage and may make repair/re-prompt calls when outputs are invalid. The default mode is `isolated`; `--mode pipeline` chains model outputs between stages.

## Metrics and limitations

| Metric | What it reports |
|---|---|
| First-pass validity | Raw response parses and passes its output schema |
| Final validity | Valid after supported JSON repair and one error-guided re-prompt |
| Extractor | Mean field score |
| Classifier | Category accuracy and macro-F1, plus priority and route accuracy |
| Validator | Rule-violation F1 |
| Summarizer | Required-mention/follow-up rubric and ROUGE-L |
| Latency | Per-case p50/p95; includes repair/re-prompt calls |
| Tokens and cost | Provider-reported token counts and configured price; hosted costs must be verified against provider billing |

An invalid final response scores zero for its task metric. Mock-model results test the harness only and must not be presented as model-performance results. The classifier prompt-version A/B test was run on GPT-OSS 20B; the version change has not been tested on Qwen3-8B or DeepSeek V4.1 Flash.

The project conventions set response SLAs to P1=1 hour, P2=4 hours, P3=24 hours, and P4=96 hours, and define routing, category boundaries, priority thresholds, and rules R1-R6. See `schemas/common.py` and `schemas/rules.py`. Confirm policy assumptions (including urgent RITM priority) with the appropriate owner before operational use.

## AI-use declaration

I used Copilot in VS Code to help write and update the code and project documents. I provided the ticket-label rules and reviewed the expected answers in the test set.
