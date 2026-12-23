# Contributing

Thanks for your interest in agent-check!

## Development setup

```bash
git clone https://github.com/SunsetSu/agent-check.git
cd agent-check
pip install -e . pytest
pytest -q
```

## Guidelines

- Keep the zero-runtime-dependency promise: standard library only.
- Every new check type or runner needs a test in `tests/` and a README entry.
- Run the examples before opening a PR:
  `agent-check run examples/cases.jsonl --answers examples/answers.jsonl`
- Small, focused PRs are easier to review than large ones.

## Reporting issues

Please include your Python version, the command you ran, and a minimal
cases/answers example that reproduces the problem. Never paste real API keys.
