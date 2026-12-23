# Changelog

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
