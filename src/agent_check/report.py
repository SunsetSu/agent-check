"""Render evaluation results as JSON, Markdown, HTML, or JUnit XML."""
from __future__ import annotations

import html
import json
from typing import Any
from xml.sax.saxutils import escape as xml_escape

from .core import CaseResult, summarize
from .redact import redact_results


def _maybe_redact(results: list[CaseResult], redact: bool) -> list[CaseResult]:
    return redact_results(results) if redact else results


def to_json(
    results: list[CaseResult],
    comparison: dict[str, Any] | None = None,
    redact: bool = False,
) -> str:
    results = _maybe_redact(results, redact)
    payload: dict[str, Any] = {
        "summary": summarize(results),
        "comparison": comparison,
        "cases": [
            {
                "id": r.case_id,
                "passed": r.passed,
                "runs": r.runs,
                "pass_count": r.effective_pass_count,
                "pass_rate": round(r.pass_rate, 4),
                "flaky": r.flaky,
                "stability": round(r.stability, 4),
                "latency_ms": r.latency_ms,
                "ttft_ms": r.ttft_ms,
                "tool_calls": r.tool_calls,
                "prompt_tokens": r.prompt_tokens,
                "completion_tokens": r.completion_tokens,
                "cost": r.cost,
                "output": r.output,
                "error": r.error,
                "checks": [
                    {"type": c.type, "passed": c.passed, "detail": c.detail} for c in r.checks
                ],
            }
            for r in results
        ],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def to_markdown(
    results: list[CaseResult],
    comparison: dict[str, Any] | None = None,
    redact: bool = False,
) -> str:
    results = _maybe_redact(results, redact)
    s = summarize(results)
    lines = [
        "# agent-check report",
        "",
        (f"- Total: {s['total']}  Passed: {s['passed']}  Failed: {s['failed']}  "
        f"Pass rate: {s['pass_rate']:.1%}"),
        f"- Avg latency: {s['avg_latency_ms']} ms  Max latency: {s['max_latency_ms']} ms",
        f"- Avg TTFT: {s['avg_ttft_ms']} ms  Max TTFT: {s['max_ttft_ms']} ms",
        (f"- Tokens: {s['total_tokens']} (prompt {s['prompt_tokens']} + completion {s['completion_tokens']})  "
        f"Total cost: {s['total_cost']}  Avg cost/case: {s['avg_cost_per_case']}"),
    ]
    if s["repeat"] > 1:
        lines.append(
            f"- Repeat: {s['repeat']} runs/case  Flaky cases: {s['flaky_count']}"
            f" ({s['flaky_rate']:.1%})  Avg stability: {s['avg_stability']:.1%}"
        )
    lines += [
        "",
        "| Case | Result | Latency (ms) | Failed checks |",
        "| --- | --- | --- | --- |",
    ]
    for r in results:
        failed = "; ".join(f"{c.type}: {c.detail}" for c in r.checks if not c.passed)
        if r.error:
            failed = (failed + "; " if failed else "") + r.error
        result = "PASS" if r.passed else "FAIL"
        if r.runs > 1:
            result += f" ({r.effective_pass_count}/{r.runs}" + (
                ", flaky)" if r.flaky else ")"
            )
        lines.append(
            f"| {r.case_id} | {result} | "
            f"{'' if r.latency_ms is None else round(r.latency_ms)} | {failed} |"
        )
    if s["repeat"] > 1 and s["flaky_cases"]:
        lines += ["", "## Flaky cases", ""]
        for r in results:
            if r.flaky:
                lines.append(
                    f"- {r.case_id}: passed {r.effective_pass_count}/{r.runs} runs"
                    f" (stability {r.stability:.1%})"
                )
    if comparison:
        lines += ["", "## Baseline comparison", "",
                  f"- Pass rate: {comparison['baseline_pass_rate']:.1%} -> {comparison['current_pass_rate']:.1%}",
                  f"- Regressed: {', '.join(comparison['regressed']) or 'none'}",
                  f"- Improved: {', '.join(comparison['improved']) or 'none'}",
                  (f"- New: {', '.join(comparison['new_cases']) or 'none'}  "
                   f"Removed: {', '.join(comparison['removed_cases']) or 'none'}")]
    return "\n".join(lines) + "\n"


def to_html(
    results: list[CaseResult],
    comparison: dict[str, Any] | None = None,
    redact: bool = False,
) -> str:
    results = _maybe_redact(results, redact)
    s = summarize(results)
    rows = []
    for r in results:
        failed = "<br>".join(
            html.escape(f"{c.type}: {c.detail}") for c in r.checks if not c.passed
        )
        if r.error:
            failed = (failed + "<br>" if failed else "") + html.escape(r.error)
        badge = (
            '<span style="background:#e6f4ea;color:#137333;padding:2px 10px;'
            'border-radius:999px;font-weight:600">PASS</span>'
            if r.passed
            else '<span style="background:#fce8e6;color:#a50e0e;padding:2px 10px;'
            'border-radius:999px;font-weight:600">FAIL</span>'
        )
        if r.runs > 1:
            label = f"{r.effective_pass_count}/{r.runs} runs"
            if r.flaky:
                badge += (
                    ' <span style="background:#fef7e0;color:#b06000;padding:2px 10px;'
                    f'border-radius:999px;font-weight:600">FLAKY {label}</span>'
                )
            else:
                badge += f' <span style="color:#57606a">{label}</span>'
        rows.append(
            f'<tr data-status="{"pass" if r.passed else "fail"}">'
            f"<td>{html.escape(r.case_id)}</td><td>{badge}</td>"
            f"<td>{'' if r.latency_ms is None else round(r.latency_ms)}</td>"
            f"<td>{failed}</td>"
            f"<td><details><summary>output</summary><pre>{html.escape(r.output)}</pre></details></td>"
            "</tr>"
        )
    flaky_cards = ""
    if s["repeat"] > 1:
        flaky_cards = (
            f'<div class="card"><b>{s["flaky_count"]} ({s["flaky_rate"]:.1%})</b>'
            f'flaky cases (repeat {s["repeat"]}x)</div>'
            f'<div class="card"><b>{s["avg_stability"]:.1%}</b>avg stability</div>'
        )
    comparison_html = ""
    if comparison:
        regressed = ", ".join(comparison["regressed"]) or "none"
        improved = ", ".join(comparison["improved"]) or "none"
        comparison_html = (
            '<div class="card" style="margin:0 0 16px">'
            f"<b>Baseline {comparison['baseline_pass_rate']:.1%} -> {comparison['current_pass_rate']:.1%}</b>"
            f"Regressed: {html.escape(regressed)}<br>Improved: {html.escape(improved)}</div>"
        )
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>agent-check report</title>
<style>
body{{font-family:-apple-system,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;
margin:0;background:#f6f7f9;color:#1f2328}}
main{{max-width:960px;margin:0 auto;padding:24px 16px 48px}}
header{{background:linear-gradient(135deg,#2563eb,#7c3aed);color:#fff;
border-radius:16px;padding:24px}}
.cards{{display:flex;gap:12px;flex-wrap:wrap;margin:16px 0}}
.card{{background:#fff;border-radius:12px;padding:14px 18px;min-width:130px;
box-shadow:0 1px 3px rgba(0,0,0,.08)}}
.card b{{font-size:26px;display:block}}
table{{width:100%;border-collapse:collapse;background:#fff;border-radius:12px;overflow:hidden}}
th,td{{text-align:left;padding:10px 12px;border-bottom:1px solid #eaecef;vertical-align:top}}
pre{{white-space:pre-wrap;margin:0;font-size:12px;color:#57606a}}
</style></head><body><main>
<header><h1 style="margin:0">agent-check report</h1>
<p style="margin:8px 0 0;opacity:.9">Golden-set acceptance results for your LLM / Agent</p></header>
<div class="cards">
<div class="card"><b>{s['pass_rate']:.1%}</b>pass rate</div>
<div class="card"><b>{s['passed']}/{s['total']}</b>cases passed</div>
<div class="card"><b>{s['avg_latency_ms']}</b>avg latency (ms)</div>
<div class="card"><b>{s['max_latency_ms']}</b>max latency (ms)</div>
<div class="card"><b>{s['avg_ttft_ms']}</b>avg TTFT (ms)</div>
<div class="card"><b>{s['total_tokens']}</b>total tokens</div>
<div class="card"><b>{s['total_cost']}</b>total cost</div>
{flaky_cards}
</div>
{comparison_html}
<p>
<button onclick="filterRows('all')">All</button>
<button onclick="filterRows('pass')">Passed</button>
<button onclick="filterRows('fail')">Failed</button>
<input id="q" placeholder="Search cases..." oninput="searchRows(this.value)">
</p>
<table><thead><tr><th>Case</th><th>Result</th><th>Latency (ms)</th>
<th>Failed checks</th><th>Output</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>
</main>
<script>
function filterRows(s){{document.querySelectorAll('tbody tr').forEach(function(r){{
r.style.display=(s==='all'||r.dataset.status===s)?'':'none';}});}}
function searchRows(q){{q=q.toLowerCase();document.querySelectorAll('tbody tr').forEach(function(r){{
r.style.display=r.textContent.toLowerCase().includes(q)?'':'none';}});}}
</script></body></html>
"""


def to_junit(
    results: list[CaseResult],
    comparison: dict[str, Any] | None = None,
    redact: bool = False,
) -> str:
    """Standard JUnit XML for Jenkins/GitLab/Azure CI test reporting."""
    results = _maybe_redact(results, redact)
    s = summarize(results)
    total_time = sum((r.latency_ms or 0) for r in results) / 1000
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        "<testsuites>",
        (
            f'  <testsuite name="agent-check" tests="{s["total"]}" '
            f'failures="{s["failed"]}" errors="0" skipped="0" '
            f'time="{total_time:.3f}">'
        ),
    ]
    for r in results:
        case_time = (r.latency_ms or 0) / 1000
        attrs = (
            f'name="{xml_escape(r.case_id, {chr(34): "&quot;"})}" '
            f'classname="agent-check" time="{case_time:.3f}"'
        )
        if r.passed:
            lines.append(f"    <testcase {attrs}/>")
            continue
        messages = [f"{c.type}: {c.detail}" for c in r.checks if not c.passed]
        if r.flaky:
            messages.append(
                f"flaky: passed {r.effective_pass_count}/{r.runs} runs"
            )
        if r.error:
            messages.append(r.error)
        message = "; ".join(messages) or "failed"
        body = message
        if r.output:
            body += f"\n\nOutput:\n{r.output}"
        lines.append(f"    <testcase {attrs}>")
        lines.append(
            f'      <failure message="{xml_escape(message, {chr(34): "&quot;"})}">'
            f"{xml_escape(body)}</failure>"
        )
        lines.append("    </testcase>")
    lines += ["  </testsuite>", "</testsuites>"]
    return "\n".join(lines) + "\n"
