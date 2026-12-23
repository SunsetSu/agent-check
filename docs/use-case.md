# Use case: catching a silent regression before it ships

This is the workflow agent-check was built for, demonstrated end to end
with the files in `examples/regression/`.

## The setup

A sales calculation-report agent must quote the right total. The golden
set has one case: unit price 320, quantity 4, expected total 1280.

```bash
agent-check run examples/regression/cases.jsonl \
  --answers examples/regression/answers-v1.jsonl \
  --json report.json
# [PASS] report-total
# 1/1 passed (100.0%)
```

`report.json` is now the baseline. Commit it.

## The regression

Someone tweaks the prompt. The agent now answers with a discounted total
of 1152 — fluent, confident, and wrong. Nothing crashes, so without a
golden set this ships.

```bash
agent-check run examples/regression/cases.jsonl \
  --answers examples/regression/answers-v2.jsonl \
  --baseline report.json --json report.json
# [FAIL] report-total - no number within 0.01 of 1280
# Baseline pass rate: 100.0% -> current 0.0%
# REGRESSED (1): report-total
```

Exit code is non-zero, so CI blocks the merge. The regression is caught
by a deterministic numeric check — no judge model, no flakiness.

## Why this matters

Prompt and model changes fail silently: outputs stay fluent while facts
drift. A golden set plus baseline comparison turns "looks fine" into a
number that either holds or blocks the release.
