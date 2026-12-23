"""Run history and dataset versioning (--history / agent-check history).

Each run appends one JSON line: when, which dataset (declared
``dataset_version`` and/or a content hash), pass rate, latency, TTFT, and
cost. ``agent-check history`` prints the trend so quality drift is visible
across prompt/model changes, not just against one baseline.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from typing import Any

from .core import CaseResult, summarize


def split_dataset_meta(
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Split optional meta rows out of a cases file.

    A meta row looks like {"_meta": {"dataset_version": "v3"}} or
    {"dataset_version": "v3"} and has no "id". Everything else is a case.
    """
    cases: list[dict[str, Any]] = []
    meta: dict[str, Any] = {}
    for row in rows:
        if "_meta" in row and isinstance(row["_meta"], dict):
            meta.update(row["_meta"])
        elif "dataset_version" in row and "id" not in row:
            meta["dataset_version"] = row["dataset_version"]
        else:
            cases.append(row)
    return cases, meta


def dataset_hash(cases: list[dict[str, Any]]) -> str:
    """Stable short hash of the case content; changes when cases change."""
    canonical = json.dumps(cases, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def build_history_record(
    results: list[CaseResult],
    cases: list[dict[str, Any]],
    meta: dict[str, Any] | None = None,
    cases_path: str = "",
    model: str = "",
) -> dict[str, Any]:
    s = summarize(results)
    meta = meta or {}
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_version": meta.get("dataset_version"),
        "dataset_hash": dataset_hash(cases),
        "cases_file": cases_path,
        "model": model or None,
        "total": s["total"],
        "passed": s["passed"],
        "pass_rate": s["pass_rate"],
        "avg_latency_ms": s["avg_latency_ms"],
        "avg_ttft_ms": s["avg_ttft_ms"],
        "total_cost": s["total_cost"],
    }


def append_history(path: str, record: dict[str, Any]) -> None:
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_history(path: str) -> list[dict[str, Any]]:
    if not os.path.isfile(path):
        return []
    records: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # tolerate a torn last line
    return records


def format_history(records: list[dict[str, Any]], limit: int | None = None) -> str:
    if not records:
        return "No history records yet. Run with --history history.jsonl to start tracking."
    shown = records[-limit:] if limit else records
    lines = [
        (f"{'timestamp':<22} {'dataset':<18} {'pass':>9} {'rate':>7} "
         f"{'Δrate':>7} {'avg ms':>8} {'ttft ms':>8} {'cost':>9}"),
        "-" * 96,
    ]
    previous_rate: float | None = None
    # Delta is versus the previous record overall, even when limited.
    start = len(records) - len(shown)
    if start > 0:
        previous_rate = records[start - 1].get("pass_rate")
    for record in shown:
        rate = record.get("pass_rate") or 0.0
        delta = "" if previous_rate is None else f"{(rate - previous_rate) * 100:+.1f}%"
        dataset = str(record.get("dataset_version") or record.get("dataset_hash") or "-")
        lines.append(
            f"{str(record.get('timestamp', ''))[:19]:<22} {dataset:<18} "
            f"{record.get('passed', '-')}/{record.get('total', '-'):<7} "
            f"{rate:>6.1%} {delta:>7} "
            f"{_fmt(record.get('avg_latency_ms')):>8} "
            f"{_fmt(record.get('avg_ttft_ms')):>8} "
            f"{_fmt(record.get('total_cost')):>9}"
        )
        previous_rate = rate
    first, last = records[0], records[-1]
    if len(records) > 1:
        change = ((last.get("pass_rate") or 0) - (first.get("pass_rate") or 0)) * 100
        lines.append(
            f"\n{len(records)} runs: pass rate {first.get('pass_rate', 0):.1%} -> "
            f"{last.get('pass_rate', 0):.1%} ({change:+.1f} pts)"
        )
    return "\n".join(lines)


def _fmt(value: Any) -> str:
    return "-" if value is None else str(value)
