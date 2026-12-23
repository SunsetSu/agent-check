"""Command line interface for agent-check."""
from __future__ import annotations

import argparse
import sys

from .core import load_jsonl, run_with_answers, run_with_command, summarize
from .report import to_html, to_json, to_markdown


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="agent-check",
        description="Acceptance-test LLM/Agent outputs against a golden set.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run golden cases and check the outputs")
    run.add_argument("cases", help="golden cases file (JSONL)")
    source = run.add_mutually_exclusive_group(required=True)
    source.add_argument("--answers", help="answers file (JSONL with id/output/latency_ms)")
    source.add_argument(
        "--cmd",
        help="shell command to run per case; case input is passed on stdin, stdout is the output",
    )
    run.add_argument("--timeout", type=float, default=60.0, help="per-case command timeout (s)")
    run.add_argument("--min-pass-rate", type=float, default=1.0,
                     help="exit non-zero if pass rate is below this (default 1.0)")
    run.add_argument("--json", dest="json_path", help="write JSON report to this path")
    run.add_argument("--md", dest="md_path", help="write Markdown report to this path")
    run.add_argument("--html", dest="html_path", help="write HTML report to this path")

    args = parser.parse_args(argv)
    cases = load_jsonl(args.cases)
    if args.answers:
        results = run_with_answers(cases, load_jsonl(args.answers))
    else:
        results = run_with_command(cases, args.cmd, timeout=args.timeout)

    for path, content in (
        (args.json_path, to_json(results)),
        (args.md_path, to_markdown(results)),
        (args.html_path, to_html(results)),
    ):
        if path:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(content)

    s = summarize(results)
    for r in results:
        mark = "PASS" if r.passed else "FAIL"
        detail = r.error or "; ".join(c.detail for c in r.checks if not c.passed)
        print(f"[{mark}] {r.case_id}" + (f" - {detail}" if detail else ""))
    print(
        f"\n{s['passed']}/{s['total']} passed ({s['pass_rate']:.1%}), "
        f"avg latency {s['avg_latency_ms']} ms"
    )
    return 0 if s["pass_rate"] >= args.min_pass_rate else 1


if __name__ == "__main__":
    sys.exit(main())
