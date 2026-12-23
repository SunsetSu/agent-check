"""Core evaluation logic for agent-check.

A golden case describes an input and a list of checks. An answer provides the
model/agent output for that case. Evaluation is dependency free so it can run
anywhere, including CI. Checks range from deterministic string assertions to
semantic similarity and LLM-as-judge scoring.
"""
from __future__ import annotations

import json
import math
import re
import subprocess
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

# A judge takes (case, output, check) and returns (passed, detail).
Judge = Callable[[dict[str, Any], str, dict[str, Any]], "tuple[bool, str]"]
# An embedder takes a text and returns a vector.
Embedder = Callable[[str], list[float]]
# A plugin check takes (case, output, context) and returns (passed, message)
# or a plain bool. Context carries check/latency_ms/ttft_ms/tool_calls.
PluginCheck = Callable[[dict[str, Any], str, dict[str, Any]], Any]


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
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cost: float | None = None
    ttft_ms: float | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    # Flaky detection (--repeat N): how many times this case ran and how
    # many of those runs passed. Defaults describe a single run, so
    # repeat=1 results behave exactly as before.
    runs: int = 1
    pass_count: int | None = None

    @property
    def effective_pass_count(self) -> int:
        return self.pass_count if self.pass_count is not None else int(self.passed)

    @property
    def pass_rate(self) -> float:
        """Fraction of repeated runs that passed, in [0, 1]."""
        return self.effective_pass_count / self.runs if self.runs else 0.0

    @property
    def flaky(self) -> bool:
        """True when repeated runs disagree: sometimes pass, sometimes fail."""
        return 0 < self.effective_pass_count < self.runs

    @property
    def stability(self) -> float:
        """How consistent repeated runs are, in [0.5, 1] (1 = always same)."""
        rate = self.pass_rate
        return max(rate, 1.0 - rate)


@dataclass
class Pricing:
    """Price per 1K tokens, in whatever currency the user reports in."""

    input_per_1k: float = 0.0
    output_per_1k: float = 0.0

    def cost(self, prompt_tokens: int | None, completion_tokens: int | None) -> float | None:
        if prompt_tokens is None and completion_tokens is None:
            return None
        return round(
            (prompt_tokens or 0) / 1000 * self.input_per_1k
            + (completion_tokens or 0) / 1000 * self.output_per_1k,
            6,
        )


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


def _ngrams(text: str, n: int = 2) -> Counter:
    cleaned = re.sub(r"\s+", "", text.lower())
    if len(cleaned) < n:
        return Counter(cleaned)
    return Counter(cleaned[i : i + n] for i in range(len(cleaned) - n + 1))


def text_similarity(a: str, b: str) -> float:
    """Character n-gram cosine similarity in [0, 1].

    Works reasonably for both Chinese and English without any embedding
    model or dependency. It measures surface-semantic overlap, not deep
    meaning; use an LLM judge when meaning matters more than wording.
    """
    va, vb = _ngrams(a), _ngrams(b)
    if not va or not vb:
        return 0.0
    dot = sum(va[k] * vb[k] for k in va.keys() & vb.keys())
    norm = math.sqrt(sum(v * v for v in va.values())) * math.sqrt(
        sum(v * v for v in vb.values())
    )
    return round(dot / norm, 4) if norm else 0.0


def normalize_tool_calls(raw: Any) -> list[dict[str, Any]]:
    """Normalize tool calls from answers files or OpenAI-style responses.

    Accepts items like {"name": ..., "arguments": {...}},
    {"function": {"name": ..., "arguments": "{\"x\": 1}"}} (OpenAI wire
    format, arguments as a JSON string), {"name": ..., "args"/"input": ...},
    or plain name strings. Returns [{"name": str, "arguments": dict}].
    """
    calls: list[dict[str, Any]] = []
    if not isinstance(raw, list):
        return calls
    for item in raw:
        if isinstance(item, str):
            calls.append({"name": item, "arguments": {}})
            continue
        if not isinstance(item, dict):
            continue
        fn: dict[str, Any] = item["function"] if isinstance(item.get("function"), dict) else {}
        name = str(item.get("name") or fn.get("name") or "")
        args: Any = None
        for key in ("arguments", "args", "input", "parameters"):
            if key in item:
                args = item[key]
                break
            if key in fn:
                args = fn[key]
                break
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except json.JSONDecodeError:
                args = {"_raw": args}
        if not isinstance(args, dict):
            args = {} if args is None else {"_value": args}
        calls.append({"name": name, "arguments": args})
    return calls


def _is_subset(expected: Any, actual: Any) -> bool:
    """True when expected is contained in actual (dicts match by subset)."""
    if isinstance(expected, dict):
        return isinstance(actual, dict) and all(
            key in actual and _is_subset(val, actual[key])
            for key, val in expected.items()
        )
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(expected) == len(actual)
            and all(_is_subset(e, a) for e, a in zip(expected, actual))
        )
    return bool(expected == actual)


def _tool_call_matches(expected: dict[str, Any], actual: dict[str, Any]) -> bool:
    if expected.get("name") and expected["name"] != actual.get("name"):
        return False
    expected_args = expected.get("arguments") or {}
    return _is_subset(expected_args, actual.get("arguments") or {})


def check_tool_calls(
    expected_raw: Any, actual_raw: Any, mode: str = "exact"
) -> tuple[bool, str]:
    """Compare an expected tool-call trajectory with the actual one.

    Modes: "exact" (same calls, same order), "subsequence" (expected calls
    appear in order, extra actual calls allowed), "set" (same calls in any
    order). Expected arguments match by subset, so a case only pins the
    arguments it cares about.
    """
    expected = normalize_tool_calls(expected_raw)
    actual = normalize_tool_calls(actual_raw)
    names = lambda calls: [c["name"] for c in calls]
    if mode == "exact":
        ok = len(expected) == len(actual) and all(
            _tool_call_matches(e, a) for e, a in zip(expected, actual)
        )
    elif mode == "subsequence":
        pos = 0
        for call in actual:
            if pos < len(expected) and _tool_call_matches(expected[pos], call):
                pos += 1
        ok = pos == len(expected)
    elif mode == "set":
        remaining = list(actual)
        ok = len(expected) == len(actual)
        if ok:
            for exp in expected:
                hit = next(
                    (i for i, act in enumerate(remaining)
                     if _tool_call_matches(exp, act)),
                    None,
                )
                if hit is None:
                    ok = False
                    break
                remaining.pop(hit)
    else:
        return False, f"unknown tool_calls mode: {mode!r} (exact/subsequence/set)"
    if ok:
        return True, f"tool calls {names(actual)} match ({mode})"
    return False, (
        f"tool calls mismatch ({mode}): expected {names(expected)}, "
        f"got {names(actual)}"
    )


def _check(
    check: dict[str, Any],
    case: dict[str, Any],
    output: str,
    latency_ms: float | None,
    judge: Judge | None,
    embedder: Embedder | None = None,
    context: dict[str, Any] | None = None,
) -> CheckResult:
    context = context or {}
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
            limit = float(str(value))
            if latency_ms is None:
                return CheckResult(kind, False, "latency not recorded")
            ok = latency_ms <= limit
            return CheckResult(kind, ok, "" if ok else f"latency {latency_ms:.0f}ms > {limit:.0f}ms")
        if kind == "min_length":
            ok = len(output.strip()) >= int(str(value))
            return CheckResult(kind, ok, "" if ok else f"output shorter than {value} characters")
        if kind == "similarity":
            reference = str(check.get("reference") or case.get("expected") or "")
            threshold = float(check.get("threshold", 0.6))
            if not reference:
                return CheckResult(kind, False, "similarity check needs a reference text")
            score = text_similarity(output, reference)
            ok = score >= threshold
            return CheckResult(
                kind, ok, f"similarity {score:.2f} (threshold {threshold:.2f})"
            )
        if kind == "embedding_similarity":
            reference = str(check.get("reference") or case.get("expected") or "")
            threshold = float(check.get("threshold", 0.8))
            if not reference:
                return CheckResult(kind, False, "embedding_similarity needs a reference text")
            if embedder is None:
                return CheckResult(
                    kind, False,
                    "embedding_similarity needs an embedding model (--embedding-model)",
                )
            va, vb = embedder(output), embedder(reference)
            dot = sum(x * y for x, y in zip(va, vb))
            norm = math.sqrt(sum(x * x for x in va)) * math.sqrt(sum(y * y for y in vb))
            score = round(dot / norm, 4) if norm else 0.0
            return CheckResult(
                kind, score >= threshold,
                f"embedding similarity {score:.2f} (threshold {threshold:.2f})",
            )
        if kind == "tool_calls":
            expected_calls: Any = check.get("expected", value)
            if expected_calls is None:
                return CheckResult(kind, False, "tool_calls check needs 'expected'")
            passed, detail = check_tool_calls(
                expected_calls, context.get("tool_calls") or [],
                str(check.get("mode", "exact")),
            )
            return CheckResult(kind, passed, detail)
        if kind == "max_ttft_ms":
            limit = float(str(value))
            ttft: Any = context.get("ttft_ms")
            if ttft is None:
                return CheckResult(kind, False, "ttft not recorded (needs --stream)")
            ok = float(ttft) <= limit
            return CheckResult(
                kind, ok, "" if ok else f"ttft {float(ttft):.0f}ms > {limit:.0f}ms"
            )
        if kind == "llm_judge":
            if judge is None:
                return CheckResult(
                    kind, False, "llm_judge check needs a judge model (--judge-model)"
                )
            passed, detail = judge(case, output, check)
            return CheckResult(kind, passed, detail)
        plugins = context.get("plugins") or {}
        if kind in plugins:
            result = plugins[kind](case, output, {**context, "check": check})
            if isinstance(result, tuple):
                passed, detail = bool(result[0]), str(result[1] if len(result) > 1 else "")
            else:
                passed, detail = bool(result), ""
            return CheckResult(kind, passed, detail)
        return CheckResult(kind or "unknown", False, f"unknown check type: {kind!r}")
    except Exception as exc:  # noqa: BLE001 - a broken check is a failed check, never a crash
        return CheckResult(kind or "unknown", False, f"check error: {exc}")


def evaluate_case(
    case: dict[str, Any],
    output: str,
    latency_ms: float | None = None,
    judge: Judge | None = None,
    embedder: Embedder | None = None,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    pricing: Pricing | None = None,
    ttft_ms: float | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    plugins: dict[str, PluginCheck] | None = None,
) -> CaseResult:
    normalized_calls = normalize_tool_calls(tool_calls or [])
    context: dict[str, Any] = {
        "latency_ms": latency_ms,
        "ttft_ms": ttft_ms,
        "tool_calls": normalized_calls,
        "plugins": plugins or {},
    }
    checks = [
        _check(c, case, output, latency_ms, judge, embedder, context)
        for c in case.get("checks", [])
    ]
    return CaseResult(
        case_id=str(case.get("id", "")),
        passed=all(c.passed for c in checks),
        output=output,
        latency_ms=latency_ms,
        checks=checks,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cost=pricing.cost(prompt_tokens, completion_tokens) if pricing else None,
        ttft_ms=ttft_ms,
        tool_calls=normalized_calls,
    )


def run_with_answers(
    cases: list[dict[str, Any]],
    answers: list[dict[str, Any]],
    judge: Judge | None = None,
    pricing: Pricing | None = None,
    embedder: Embedder | None = None,
    plugins: dict[str, PluginCheck] | None = None,
) -> list[CaseResult]:
    by_id = {str(a.get("id", "")): a for a in answers}
    results: list[CaseResult] = []
    for case in cases:
        case_id = str(case.get("id", ""))
        answer = by_id.get(case_id)
        if answer is None:
            results.append(CaseResult(case_id, False, error="no answer for this case"))
            continue
        latency = answer.get("latency_ms")
        usage = answer.get("usage") or {}
        results.append(
            evaluate_case(
                case,
                str(answer.get("output", "")),
                float(latency) if latency is not None else None,
                judge=judge,
                embedder=embedder,
                prompt_tokens=answer.get("prompt_tokens", usage.get("prompt_tokens")),
                completion_tokens=answer.get(
                    "completion_tokens", usage.get("completion_tokens")
                ),
                pricing=pricing,
                ttft_ms=(
                    float(answer["ttft_ms"]) if answer.get("ttft_ms") is not None else None
                ),
                tool_calls=answer.get("tool_calls") or [],
                plugins=plugins,
            )
        )
    return results


def run_with_command(
    cases: list[dict[str, Any]],
    command: str,
    timeout: float = 60.0,
    judge: Judge | None = None,
    embedder: Embedder | None = None,
    plugins: dict[str, PluginCheck] | None = None,
) -> list[CaseResult]:
    """Run a shell command per case; the case input is passed on stdin."""
    results: list[CaseResult] = []
    for case in cases:
        case_id = str(case.get("id", ""))
        start = time.perf_counter()
        try:
            proc = subprocess.run(
                command,
                shell=True,
                check=False,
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
            results.append(evaluate_case(case, proc.stdout.strip(), latency_ms, judge=judge,
                                          embedder=embedder, plugins=plugins))
        except subprocess.TimeoutExpired:
            results.append(CaseResult(case_id, False, error=f"command timed out after {timeout}s"))
    return results


def aggregate_repeats(run_results: list[list[CaseResult]]) -> list[CaseResult]:
    """Collapse N repeated runs of the same cases into one result per case.

    A case counts as passed only when every run passed (strict), so a
    flaky case fails the gate instead of hiding behind a lucky run. The
    representative output/checks come from the first failing run when one
    exists (that is the run worth debugging), else the first run. Latency
    and TTFT are averaged; tokens and cost are summed across runs.
    """
    if not run_results:
        return []
    if len(run_results) == 1:
        return list(run_results[0])
    aggregated: list[CaseResult] = []
    for index, first in enumerate(run_results[0]):
        runs = [batch[index] for batch in run_results if index < len(batch)]
        pass_count = sum(1 for r in runs if r.passed)
        representative = next((r for r in runs if not r.passed), runs[0])

        def _avg(values: list[float]) -> float | None:
            return round(sum(values) / len(values), 1) if values else None

        def _sum_int(values: list[int]) -> int | None:
            return sum(values) if values else None

        costs = [r.cost for r in runs if r.cost is not None]
        aggregated.append(
            CaseResult(
                case_id=first.case_id,
                passed=pass_count == len(runs),
                output=representative.output,
                latency_ms=_avg(
                    [r.latency_ms for r in runs if r.latency_ms is not None]
                ),
                checks=representative.checks,
                error=representative.error,
                prompt_tokens=_sum_int(
                    [r.prompt_tokens for r in runs if r.prompt_tokens is not None]
                ),
                completion_tokens=_sum_int(
                    [r.completion_tokens for r in runs
                     if r.completion_tokens is not None]
                ),
                cost=round(sum(costs), 6) if costs else None,
                ttft_ms=_avg([r.ttft_ms for r in runs if r.ttft_ms is not None]),
                tool_calls=representative.tool_calls,
                runs=len(runs),
                pass_count=pass_count,
            )
        )
    return aggregated


def summarize(results: list[CaseResult]) -> dict[str, Any]:
    total = len(results)
    passed = sum(1 for r in results if r.passed)
    latencies = [r.latency_ms for r in results if r.latency_ms is not None]
    prompt_tokens = sum(r.prompt_tokens or 0 for r in results)
    completion_tokens = sum(r.completion_tokens or 0 for r in results)
    costs = [r.cost for r in results if r.cost is not None]
    ttfts = [r.ttft_ms for r in results if r.ttft_ms is not None]
    flaky_cases = [r.case_id for r in results if r.flaky]
    return {
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "avg_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else None,
        "max_latency_ms": round(max(latencies), 1) if latencies else None,
        "prompt_tokens": prompt_tokens or None,
        "completion_tokens": completion_tokens or None,
        "total_tokens": (prompt_tokens + completion_tokens) or None,
        "total_cost": round(sum(costs), 6) if costs else None,
        "avg_cost_per_case": round(sum(costs) / len(costs), 6) if costs else None,
        "avg_ttft_ms": round(sum(ttfts) / len(ttfts), 1) if ttfts else None,
        "max_ttft_ms": round(max(ttfts), 1) if ttfts else None,
        "repeat": max((r.runs for r in results), default=1),
        "flaky_cases": flaky_cases,
        "flaky_count": len(flaky_cases),
        "flaky_rate": round(len(flaky_cases) / total, 4) if total else 0.0,
        "avg_stability": (
            round(sum(r.stability for r in results) / total, 4) if total else None
        ),
    }


def case_messages(case: dict[str, Any], system_prompt: str | None = None) -> list[dict[str, str]]:
    """Build chat messages for a case, supporting multi-turn conversations.

    A case may define "messages": [{"role": "user", "content": ...}, ...]
    for multi-turn Agent evaluation; otherwise its "input" is one user turn.
    """
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    if case.get("messages"):
        messages.extend(
            {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
            for m in case["messages"]
        )
    else:
        messages.append({"role": "user", "content": str(case.get("input", ""))})
    return messages
