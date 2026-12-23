# Changelog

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
