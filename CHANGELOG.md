# Changelog

## 0.5.0 - 2026-12-23

- Multi-model matrix comparison: new `agent-check compare-models`
  subcommand runs the same golden set against several models
  (`--models a,b,c`) on one OpenAI-compatible endpoint and reports pass
  rate, avg latency, avg TTFT (`--stream`), tokens, total cost, and
  failed cases per model, with a best-model callout; per-model pricing
  via repeatable `--price MODEL=IN/OUT` (per 1K tokens) or unified
  `--price-*-per-1k`; `--json`/`--md` comparison reports, `--workers`,
  judge/embedding/plugin/`--redact` support, `--min-pass-rate` CI gate
  on the best model
- Flaky detection: `run --repeat N` executes each case N times and
  aggregates strictly (a case passes only if every run passes);
  per-case runs/pass_count/pass_rate/flaky/stability and summary
  flaky_count/flaky_rate/avg_stability in terminal, JSON, Markdown,
  HTML, and JUnit reports; `--max-flaky-rate` CI gate; `repeat` and
  `max_flaky_rate` also configurable in `agent-check.toml`;
  `--repeat 1` behavior unchanged
- Docs site: `docs/index.html`, a zero-dependency static page (inline
  CSS, dark-mode aware, mobile friendly, demo GIF) covering install,
  checks, trajectories, model comparison, flaky detection, config,
  history, plugins, TTFT, redaction, and CI; ready for GitHub Pages
  from the `docs/` folder
- Honest comparison page `docs/comparison.md` (agent-check vs
  Promptfoo vs DeepEval vs Ragas), linked from the README

## 0.4.0 - 2026-12-23

- Tool-call trajectory checks (`tool_calls`): exact / subsequence / set
  modes with argument-subset matching; actual calls from answers files
  (`tool_calls` field, OpenAI wire format accepted) or parsed live from
  HTTP responses
- JUnit XML report (`--junit report.xml`) for Jenkins/GitLab/Azure CI
- Config file support: `agent-check.toml` auto-discovered (or `--config`,
  `--no-config` to disable); CLI flags override config values. Uses
  `tomllib` on 3.11+ with a built-in subset parser fallback on 3.10
- Dataset versioning and run history: `--history history.jsonl` appends
  timestamp, dataset version (meta row `{"_meta": {"dataset_version": ...}}`)
  and content hash, pass rate, latency/TTFT, cost; new
  `agent-check history` subcommand prints the trend with pass-rate deltas
- Plugin system: `--plugin checks.py` loads custom check functions
  (`CHECKS` dict, `check_<name>` functions, or a single `check`) from
  explicitly specified local files only, with clear load errors
- Streaming HTTP runner (`--stream`): SSE parsing, per-case TTFT
  (`ttft_ms`, average in reports), streamed tool-call assembly, new
  `max_ttft_ms` check
- PII redaction (`--redact`): masks emails, Chinese mobile numbers,
  resident ID numbers, and bank cards in JSON/Markdown/HTML/JUnit
  reports; off by default
- README demo GIF (`docs/demo.gif`, generator in `docs/make_demo_gif.py`)
- New examples: tool-call cases/answers, plugin checks, config file

## 0.3.0 - 2026-12-23

- PyPI distribution name is `jokerlei-agent-check` (`agent-check` was too
  similar to an existing PyPI project); the CLI command stays `agent-check`

- Concurrent HTTP execution (`--workers`) with retry/backoff on
  rate-limit, server, and network errors (`--retries`); classified API
  errors (auth / rate_limit / server / network / bad_response)
- Multi-turn conversation cases (`messages` in golden cases)
- Multi-judge majority voting (`--judge-model a,b,c`) and judge
  calibration against human labels (`agent-check calibrate`)
- Embedding similarity checks (`embedding_similarity`, `--embedding-model`)
- Interactive HTML report: pass/fail filter, search, expandable outputs
- CI now runs ruff and mypy; PyPI trusted-publishing workflow
- Use-case doc with a runnable regression demo (`docs/use-case.md`)

## 0.2.0 - 2026-12-23

- HTTP runner for any OpenAI-compatible chat API (`--model`, `--base-url`,
  `--api-key-env`, `--system-prompt`)
- LLM-as-judge checks (`llm_judge` with a rubric, `--judge-model`)
- Semantic similarity checks (`similarity`, character n-gram cosine,
  works for Chinese and English with zero dependencies)
- Token and cost tracking (`--price-input-per-1k`, `--price-output-per-1k`)
- Baseline comparison (`--baseline report.json`): lists regressed /
  improved / new / removed cases and fails CI on regressions
- CONTRIBUTING guide and issue templates

## 0.1.0 - 2026-12-23

- Initial release: golden-set checks (contains, regex, JSON keys, numeric
  tolerance, latency), answers/command runners, JSON/Markdown/HTML reports,
  CI gate, Dockerfile.
