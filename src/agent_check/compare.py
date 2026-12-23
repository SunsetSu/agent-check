"""Baseline comparison: which cases regressed, improved, or changed?"""
from __future__ import annotations

import json
from typing import Any

from .core import CaseResult, summarize


def load_baseline(path: str) -> dict[str, bool]:
    """Load a previous agent-check JSON report as {case_id: passed}."""
    with open(path, encoding="utf-8") as fh:
        report = json.load(fh)
    return {str(c["id"]): bool(c["passed"]) for c in report.get("cases", [])}


def compare_to_baseline(
    results: list[CaseResult], baseline: dict[str, bool]
) -> dict[str, Any]:
    current = {r.case_id: r.passed for r in results}
    regressed = sorted(
        cid for cid, was in baseline.items() if was and current.get(cid) is False
    )
    improved = sorted(
        cid for cid, was in baseline.items() if not was and current.get(cid) is True
    )
    new_cases = sorted(cid for cid in current if cid not in baseline)
    removed_cases = sorted(cid for cid in baseline if cid not in current)
    baseline_pass_rate = (
        round(sum(baseline.values()) / len(baseline), 4) if baseline else 0.0
    )
    return {
        "baseline_pass_rate": baseline_pass_rate,
        "current_pass_rate": summarize(results)["pass_rate"],
        "regressed": regressed,
        "improved": improved,
        "new_cases": new_cases,
        "removed_cases": removed_cases,
    }


def format_comparison(comparison: dict[str, Any]) -> str:
    lines = [
        (f"Baseline pass rate: {comparison['baseline_pass_rate']:.1%} -> "
        f"current {comparison['current_pass_rate']:.1%}")
    ]
    if comparison["regressed"]:
        lines.append(f"REGRESSED ({len(comparison['regressed'])}): "
                     + ", ".join(comparison["regressed"]))
    if comparison["improved"]:
        lines.append(f"Improved ({len(comparison['improved'])}): "
                     + ", ".join(comparison["improved"]))
    if comparison["new_cases"]:
        lines.append("New cases: " + ", ".join(comparison["new_cases"]))
    if comparison["removed_cases"]:
        lines.append("Removed cases: " + ", ".join(comparison["removed_cases"]))
    if not comparison["regressed"] and not comparison["improved"]:
        lines.append("No case changed status versus baseline.")
    return "\n".join(lines)
