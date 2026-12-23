# agent-check ✅

[![CI](https://github.com/SunsetSu/agent-check/actions/workflows/ci.yml/badge.svg)](https://github.com/SunsetSu/agent-check/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

**Golden-set acceptance testing for LLM / Agent outputs — zero dependencies, five minutes to your first CI gate.**

Promptfoo and DeepEval are powerful and heavy. agent-check is the opposite
trade: one small CLI, standard library only, Chinese-and-English friendly,
that answers one question well — *did my prompt/model change break anything?*

> “能跑”不等于“正确”。AI 生成的代码和回答，默认不可信，直到被测试证明。

![agent-check demo](docs/demo.gif)

`agent-check` is a tiny, dependency-free Python CLI that checks model/agent
outputs against a golden set of cases with deterministic assertions, measures
latency, and produces JSON / Markdown / HTML reports you can gate CI on.

It was built for a simple workflow: **you define the spec and the acceptance
criteria, the AI writes the implementation, and this tool verifies the result**
— every prompt change, model swap, or refactor gets re-checked against the
same golden set.

## Features

- 📋 Golden cases in JSONL: input + a list of checks per case
- 🔍 Deterministic checks: `contains`, `not_contains`, `equals`, `regex`,
  `json_keys`, `numeric_tolerance`, `min_length`, `max_latency_ms`
- 🧠 Semantic checks: `similarity` (character n-gram cosine, Chinese and
  English, zero dependencies) and `llm_judge` (rubric-based LLM-as-judge)
- ▶️ Three runners: saved answers, any shell command per case (input on
  stdin), or a direct OpenAI-compatible HTTP API call (`--model`)
- 💰 Token and cost tracking with per-1K-token pricing
- 📉 Baseline comparison: `--baseline report.json` lists regressed /
  improved cases and fails CI when a case regresses
- ⚡ Concurrent execution with retry/backoff and classified API errors
- 💬 Multi-turn conversation cases for Agent memory evaluation
- ⚖️ Multi-judge majority voting plus judge calibration against human labels
- 🧭 Optional embedding similarity for true semantic matching
- 🧭 Tool-call trajectory checks (`tool_calls`): exact / subsequence / set
  matching with argument-subset matching, from answers files or live
  OpenAI-style `tool_calls` responses
- ⏱️ Streaming with TTFT: `--stream` records time-to-first-token per case,
  gate it with `max_ttft_ms`
- 📊 Reports in JSON, Markdown, standalone HTML, and JUnit XML (`--junit`)
  for Jenkins/GitLab/Azure CI test reporting
- ⚙️ Config file: `agent-check.toml` is auto-discovered, CLI flags win
- 📈 Run history: `--history history.jsonl` + `agent-check history` shows
  the pass-rate trend; datasets carry a version/hash fingerprint
- 🔌 Custom checks: `--plugin checks.py` loads your own check functions
- 🕶️ PII redaction: `--redact` masks emails, phone/ID/bank-card numbers
  in every report format
- 📊 Multi-model matrix: `agent-check compare-models` runs one golden set
  across models — pass rate, latency, TTFT, tokens, cost, failed cases
- 🎲 Flaky detection: `--repeat N` repeats each case, reports per-case
  stability, and `--max-flaky-rate` gates CI on flakiness
- 🚦 CI-friendly exit code with `--min-pass-rate`
- 🐳 Dockerfile included; zero runtime dependencies (Python ≥ 3.10 stdlib)

## Quick start

```bash
pip install jokerlei-agent-check
# or from source:
pip install -e .

# Evaluate saved answers against the golden set
agent-check run examples/cases.jsonl \
  --answers examples/answers.jsonl \
  --html report.html --md report.md --json report.json

# Or run your own agent/script per case (input via stdin)
agent-check run examples/cases.jsonl --cmd "python my_agent.py"

# Or call an OpenAI-compatible API directly (OpenAI / DeepSeek / Qwen / vLLM...)
export OPENAI_API_KEY=sk-...
agent-check run examples/cases-judge.jsonl \
  --model gpt-4o-mini \
  --judge-model gpt-4o-mini \
  --price-input-per-1k 0.00015 --price-output-per-1k 0.0006 \
  --baseline report.json --json report.json --html report.html
```

Output:

```text
[PASS] report-total
[PASS] report-json
[PASS] no-hallucinated-city
[PASS] structured-summary

4/4 passed (100.0%), avg latency 700.0 ms
```

## Golden cases

One JSON object per line:

```json
{"id": "report-total", "input": "单价 320 元，数量 4，给出总价", "checks": [
  {"type": "numeric_tolerance", "expected": 1280, "tolerance": 0.01},
  {"type": "contains", "value": "元"},
  {"type": "max_latency_ms", "value": 5000}
]}
```

Answers file (when using `--answers`), one per line:

```json
{"id": "report-total", "output": "总价为 1280 元。", "latency_ms": 820}
```

## Check types

| Type | Meaning |
| --- | --- |
| `contains` / `not_contains` | substring must / must not appear |
| `equals` | trimmed output equals `value` |
| `regex` | output matches the regular expression |
| `json_keys` | output parses as JSON and contains all listed keys |
| `numeric_tolerance` | some number in the output is within `tolerance` of `expected` |
| `min_length` | output length at least `value` characters |
| `max_latency_ms` | recorded latency at most `value` ms |
| `similarity` | n-gram cosine similarity to `reference` (or case `expected`) at least `threshold` |
| `llm_judge` | a judge model scores the answer against `rubric` (needs `--judge-model`) |
| `tool_calls` | tool-call trajectory matches `expected` (`mode`: `exact` / `subsequence` / `set`, arguments match by subset) |
| `max_ttft_ms` | streaming time-to-first-token at most `value` ms (needs `--stream`) |
| *your plugin* | any check name defined via `--plugin` (see below) |

## Tool-call trajectory checks

Final text is not the whole story for an Agent — check *what it did*:

```json
{"id": "book-flight", "input": "订明天上海到北京的机票", "checks": [
  {"type": "tool_calls", "mode": "exact", "expected": [
    {"name": "search_flights", "arguments": {"from": "上海", "to": "北京"}},
    {"name": "book_flight"}]}]}
```

Expected arguments match by subset, so you pin only what matters. Actual
calls come from the answers file (`"tool_calls": [...]`, OpenAI wire format
accepted) or live from the HTTP runner. See `examples/cases-tools.jsonl`.

## Streaming and TTFT

```bash
agent-check run cases.jsonl --model gpt-4o-mini --stream
```

Records time-to-first-token per case; reports show average TTFT and the
`max_ttft_ms` check gates it in CI.

## Config file, history, plugins, redaction

```toml
# agent-check.toml (auto-discovered; CLI flags override it)
model = "gpt-4o-mini"
stream = true
min_pass_rate = 0.95
junit = "report.xml"
history = "history.jsonl"
```

```bash
agent-check run cases.jsonl                 # uses agent-check.toml
agent-check history history.jsonl           # pass-rate trend over runs
agent-check run cases.jsonl --answers a.jsonl \
  --plugin examples/checks_plugin.py        # custom check types
agent-check run cases.jsonl --answers a.jsonl --redact --html report.html
```

A plugin is a local Python file defining `check_<name>(case, output,
context) -> (passed, message)` functions (or a `CHECKS` dict); cases then
use `{"type": "<name>"}`. Datasets can declare a version with a meta row
`{"_meta": {"dataset_version": "v3"}}`; history records it plus a content
hash, so dataset changes are visible in the trend. `--redact` masks
emails, Chinese mobile/ID numbers, and bank cards in all report formats
(best-effort regex, off by default).

## Compare models side by side

```bash
agent-check compare-models cases.jsonl \
  --models gpt-4o-mini,deepseek-chat,qwen-plus \
  --stream --workers 4 \
  --price gpt-4o-mini=0.00015/0.0006 \
  --json matrix.json --md matrix.md
```

Same golden set, every model lined up: pass rate, avg latency, avg TTFT,
tokens, total cost (per-model `--price MODEL=IN/OUT` per 1K tokens, or
unified `--price-*-per-1k`), and each model's failed cases. The best model
(highest pass rate; ties by cost, then latency) is called out, and
`--min-pass-rate` can gate CI on it.

## Flaky detection

LLM outputs wobble — a case that passed once may fail next run:

```bash
agent-check run cases.jsonl --model gpt-4o-mini \
  --repeat 5 --max-flaky-rate 0.05 --json report.json
```

Each case runs N times; a case passes only if every run passes. Reports
show per-case pass count, flaky flag, and stability, plus summary flaky
rate and average stability. `--max-flaky-rate` fails CI when too many
cases are flaky. `--repeat 1` (default) behaves exactly as before.

## How it compares

Promptfoo, DeepEval, and Ragas are mature and stronger in breadth, metric
depth, and RAG-specific evaluation. agent-check trades that for zero
dependencies, trajectory checks, and a five-minute CI gate. Honest
side-by-side: [docs/comparison.md](docs/comparison.md). Full docs:
[docs/index.html](docs/index.html) (GitHub Pages-ready).

## Use it in CI

```yaml
- run: pip install -e .
- run: agent-check run cases.jsonl --cmd "python my_agent.py" --min-pass-rate 0.95 --html report.html
```

The step fails when the pass rate drops below your threshold, so prompt or
model changes can't silently regress quality.

## Docker

```bash
docker build -t agent-check .
docker run --rm -v "$PWD:/work" -w /work agent-check \
  run examples/cases.jsonl --answers examples/answers.jsonl
```

## Development

```bash
pip install jokerlei-agent-check
# or from source:
pip install -e . pytest
pytest -q
```

## Roadmap

- [x] OpenAI-compatible HTTP runner (base URL + model + API key via env)
- [x] Cost tracking per case (tokens × price)
- [x] Baseline comparison: diff two reports and flag regressions
- [x] Semantic similarity check (n-gram cosine; embedding-based optional later)
- [x] Concurrent case execution with retry/backoff
- [x] Multi-turn conversation cases
- [x] Judge calibration and multi-judge voting
- [x] PyPI trusted-publishing workflow (release to publish)
- [x] Publish first PyPI release (`pip install jokerlei-agent-check`)
- [x] Tool-call trajectory checks for Agents
- [x] JUnit XML reports, config file, run history, plugin checks,
  streaming TTFT, PII redaction
- [x] Multi-model matrix comparison (`compare-models`)
- [x] Flaky detection (`--repeat`, stability, `--max-flaky-rate` gate)
- [x] Docs site (`docs/index.html`) and honest comparison page
  (`docs/comparison.md`)

## Use case

See [docs/use-case.md](docs/use-case.md) for a runnable demo of catching
a silent prompt regression with baseline comparison.

## Contributing

Issues and PRs are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md).
If agent-check saves you from a silent quality regression, a ⭐ helps
other people find it.

## License

MIT © JokerLEI (SunsetSu)
