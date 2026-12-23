"""Multi-model matrix comparison (agent-check compare-models).

Runs the same golden set against several models on one OpenAI-compatible
endpoint and lines the results up side by side: pass rate, latency, TTFT,
tokens, cost, and which cases each model failed. Reuses the HTTP runner
and check logic from the single-model path; models run sequentially (the
--workers concurrency applies within each model) so provider rate limits
are not multiplied by the number of models.
"""
from __future__ import annotations

import json
from typing import Any

from .core import CaseResult, Embedder, Judge, PluginCheck, Pricing, summarize
from .http_runner import ChatClient, run_with_http
from .redact import redact_results


def parse_price_specs(specs: list[str] | None) -> dict[str, Pricing]:
    """Parse --price values like ``model=input_per_1k/output_per_1k``.

    Example: ``--price gpt-4o-mini=0.00015/0.0006``. Models without a
    spec fall back to the unified --price-*-per-1k values.
    """
    prices: dict[str, Pricing] = {}
    for spec in specs or []:
        model, sep, rest = spec.partition("=")
        input_text, slash, output_text = rest.partition("/")
        if not sep or not slash or not model.strip():
            raise ValueError(
                f"invalid --price {spec!r}: expected model=input_per_1k/output_per_1k"
            )
        try:
            prices[model.strip()] = Pricing(float(input_text), float(output_text))
        except ValueError:
            raise ValueError(
                f"invalid --price {spec!r}: prices must be numbers"
            ) from None
    return prices


def compare_models(
    cases: list[dict[str, Any]],
    clients: list[ChatClient],
    judge: Judge | None = None,
    embedder: Embedder | None = None,
    workers: int = 1,
    plugins: dict[str, PluginCheck] | None = None,
    pricing_by_model: dict[str, Pricing] | None = None,
    default_pricing: Pricing | None = None,
) -> dict[str, Any]:
    """Run every case against every client; return a comparison matrix.

    The result is JSON-serializable: per-model summary + failed case ids +
    per-case outcomes, plus ``best_model`` (highest pass rate, ties broken
    by lower cost, then lower average latency).
    """
    pricing_by_model = pricing_by_model or {}
    models: list[dict[str, Any]] = []
    for client in clients:
        pricing = pricing_by_model.get(client.model, default_pricing)
        results = run_with_http(
            cases, client, judge=judge, pricing=pricing, embedder=embedder,
            workers=workers, plugins=plugins,
        )
        models.append(_model_entry(client.model, results))
    return {
        "total_cases": len(cases),
        "models": models,
        "best_model": _best_model(models),
    }


def _model_entry(model: str, results: list[CaseResult]) -> dict[str, Any]:
    return {
        "model": model,
        "summary": summarize(results),
        "failed_cases": [r.case_id for r in results if not r.passed],
        "cases": [
            {
                "id": r.case_id,
                "passed": r.passed,
                "latency_ms": r.latency_ms,
                "ttft_ms": r.ttft_ms,
                "prompt_tokens": r.prompt_tokens,
                "completion_tokens": r.completion_tokens,
                "cost": r.cost,
                "output": r.output,
                "error": r.error,
                "checks": [
                    {"type": c.type, "passed": c.passed, "detail": c.detail}
                    for c in r.checks
                ],
            }
            for r in results
        ],
    }


def _best_model(models: list[dict[str, Any]]) -> str | None:
    if not models:
        return None

    def rank(entry: dict[str, Any]) -> tuple[float, float, float]:
        s = entry["summary"]
        cost = s["total_cost"] if s["total_cost"] is not None else float("inf")
        latency = (
            s["avg_latency_ms"] if s["avg_latency_ms"] is not None else float("inf")
        )
        return (-s["pass_rate"], cost, latency)

    return str(min(models, key=rank)["model"])


def redact_matrix(matrix: dict[str, Any]) -> dict[str, Any]:
    """Mask PII in per-case outputs/errors of a matrix (for --redact).

    Rebuilds lightweight CaseResults so the shared redaction rules apply.
    """
    from .core import CheckResult

    redacted_models = []
    for entry in matrix["models"]:
        results = [
            CaseResult(
                case_id=c["id"],
                passed=c["passed"],
                output=c["output"],
                error=c["error"],
                checks=[
                    CheckResult(ch["type"], ch["passed"], ch["detail"])
                    for ch in c["checks"]
                ],
            )
            for c in entry["cases"]
        ]
        cleaned = redact_results(results)
        cases = []
        for original, clean in zip(entry["cases"], cleaned):
            case = dict(original)
            case["output"] = clean.output
            case["error"] = clean.error
            case["checks"] = [
                {"type": ch.type, "passed": ch.passed, "detail": ch.detail}
                for ch in clean.checks
            ]
            cases.append(case)
        redacted_models.append({**entry, "cases": cases})
    return {**matrix, "models": redacted_models}


def _fmt(value: Any, suffix: str = "") -> str:
    return "-" if value is None else f"{value}{suffix}"


def format_matrix(matrix: dict[str, Any]) -> str:
    """Human-readable side-by-side table for the terminal."""
    headers = ["Model", "Pass", "Rate", "Avg ms", "TTFT ms", "Tokens", "Cost"]
    rows: list[list[str]] = []
    for entry in matrix["models"]:
        s = entry["summary"]
        rows.append([
            entry["model"],
            f"{s['passed']}/{s['total']}",
            f"{s['pass_rate']:.1%}",
            _fmt(s["avg_latency_ms"]),
            _fmt(s["avg_ttft_ms"]),
            _fmt(s["total_tokens"]),
            _fmt(s["total_cost"]),
        ])
    widths = [
        max(len(headers[i]), *(len(row[i]) for row in rows)) if rows else len(headers[i])
        for i in range(len(headers))
    ]

    def line(cells: list[str]) -> str:
        return "  ".join(
            cell.ljust(widths[i]) if i == 0 else cell.rjust(widths[i])
            for i, cell in enumerate(cells)
        )

    lines = [line(headers), line(["-" * w for w in widths])]
    lines += [line(row) for row in rows]
    for entry in matrix["models"]:
        failed = ", ".join(entry["failed_cases"]) or "none"
        lines.append(f"Failed [{entry['model']}]: {failed}")
    if matrix.get("best_model"):
        lines.append(f"Best model: {matrix['best_model']}")
    return "\n".join(lines)


def matrix_to_markdown(matrix: dict[str, Any]) -> str:
    lines = [
        "# agent-check model comparison",
        "",
        f"Golden cases: {matrix['total_cases']}",
        "",
        ("| Model | Passed | Pass rate | Avg latency (ms) | Avg TTFT (ms) "
         "| Tokens | Total cost | Failed cases |"),
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for entry in matrix["models"]:
        s = entry["summary"]
        failed = ", ".join(entry["failed_cases"]) or "none"
        lines.append(
            f"| {entry['model']} | {s['passed']}/{s['total']} "
            f"| {s['pass_rate']:.1%} | {_fmt(s['avg_latency_ms'])} "
            f"| {_fmt(s['avg_ttft_ms'])} | {_fmt(s['total_tokens'])} "
            f"| {_fmt(s['total_cost'])} | {failed} |"
        )
    if matrix.get("best_model"):
        lines += ["", (f"Best model: **{matrix['best_model']}** "
                       "(highest pass rate; ties by cost, then latency)")]
    return "\n".join(lines) + "\n"


def matrix_to_json(matrix: dict[str, Any]) -> str:
    return json.dumps(matrix, ensure_ascii=False, indent=2)
