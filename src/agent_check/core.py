"""Core evaluation logic for agent-check.

A golden case describes an input and a list of checks. An answer provides the
model/agent output for that case. Evaluation is deterministic and dependency
free so it can run anywhere, including CI.
"""
from __future__ import annotations

import json
import re
import subprocess
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class CheckResult:
    type: str
    passed: bool
    detail: str = ""


@dataclass
class CaseResult:
    case_id: str
    passed: bool
    output: str = ""
    latency_ms: float | None = None
    checks: list[CheckResult] = field(default_factory=list)
    error: str = ""


def load_jsonl(path: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
    return rows


def _check(check: dict[str, Any], output: str, latency_ms: float | None) -> CheckResult:
    kind = str(check.get("type", "")).strip()
    value = check.get("value")
    try:
        if kind == "contains":
            ok = str(value) in output
            return CheckResult(kind, ok, "" if ok else f"missing substring: {value!r}")
        if kind == "not_contains":
            ok = str(value) not in output
            return CheckResult(kind, ok, "" if ok else f"forbidden substring present: {value!r}")
        if kind == "equals":
            ok = output.strip() == str(value).strip()
            return CheckResult(kind, ok, "" if ok else "output does not equal expected text")
        if kind == "regex":
            ok = re.search(str(value), output, re.DOTALL) is not None
            return CheckResult(kind, ok, "" if ok else f"regex not matched: {value!r}")
        if kind == "json_keys":
            data = json.loads(output)
            keys = value if isinstance(value, list) else [value]
            missing = [k for k in keys if not isinstance(data, dict) or k not in data]
            return CheckResult(kind, not missing, "" if not missing else f"missing JSON keys: {missing}")
        if kind == "numeric_tolerance":
            expected = float(check["expected"])
            tolerance = float(check.get("tolerance", 0))
            numbers = [float(n) for n in re.findall(r"-?\d+(?:\.\d+)?", output)]
            ok = any(abs(n - expected) <= tolerance for n in numbers)
            return CheckResult(kind, ok, "" if ok else f"no number within {tolerance} of {expected}")
        if kind == "max_latency_ms":
            limit = float(value)
            if latency_ms is None:
                return CheckResult(kind, False, "latency not recorded")
            ok = latency_ms <= limit
            return CheckResult(kind, ok, "" if ok else f"latency {latency_ms:.0f}ms > {limit:.0f}ms")
        if kind == "min_length":
            ok = len(output.strip()) >= int(value)
            return CheckResult(kind, ok, "" if ok else f"output shorter than {value} characters")
        return CheckResult(kind or "unknown", False, f"unknown check type: {kind!r}")
    except Exception as exc:  # a broken check is a failed check, never a crash
        return CheckResult(kind or "unknown", False, f"check error: {exc}")


def evaluate_case(case: dict[str, Any], output: str, latency_ms: float | None = None) -> CaseResult:
    checks = [_check(c, output, latency_ms) for c in case.get("checks", [])]
    return CaseResult(
        case_id=str(case.get("id", "")),
        passed=all(c.passed for c in checks),
        output=output,
        latency_ms=latency_ms,
        checks=checks,
    )


def run_with_answers(cases: list[dict[str, Any]], answers: list[dict[str, Any]]) -> list[CaseResult]:
    by_id = {str(a.get("id", "")): a for a in answers}
    results: list[CaseResult] = []
    for case in cases:
        case_id = str(case.get("id", ""))
        answer = by_id.get(case_id)
        if answer is None:
            results.append(CaseResult(case_id, False, error="no answer for this case"))
            continue
        latency = answer.get("latency_ms")
        results.append(
            evaluate_case(case, str(answer.get("output", "")), float(latency) if latency is not None else None)
        )
    return results


def run_with_command(cases: list[dict[str, Any]], command: str, timeout: float = 60.0) -> list[CaseResult]:
    """Run a shell command per case; the case input is passed on stdin."""
    results: list[CaseResult] = []
    for case in cases:
        case_id = str(case.get("id", ""))
        start = time.perf_counter()
        try:
            proc = subprocess.run(
                command,
                shell=True,
                input=str(case.get("input", "")),
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            latency_ms = (time.perf_counter() - start) * 1000
            if proc.returncode != 0:
                results.append(
                    CaseResult(case_id, False, output=proc.stdout, latency_ms=latency_ms,
                               error=f"command exited {proc.returncode}: {proc.stderr.strip()[:300]}")
                )
                continue
            results.append(evaluate_case(case, proc.stdout.strip(), latency_ms))
        except subprocess.TimeoutExpired:
            results.append(CaseResult(case_id, False, error=f"command timed out after {timeout}s"))
    return results


def summarize(results: list[CaseResult]) -> dict[str, Any]:
    total = len(results)
    passed = sum(1 for r in results if r.passed)
    latencies = [r.latency_ms for r in results if r.latency_ms is not None]
    return {
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "avg_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else None,
        "max_latency_ms": round(max(latencies), 1) if latencies else None,
    }
