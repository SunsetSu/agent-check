"""Example custom checks for agent-check --plugin.

Usage:
    agent-check run cases.jsonl --answers answers.jsonl \
        --plugin examples/checks_plugin.py

Then reference a check by name in a case:
    {"type": "no_hedging"}
    {"type": "mentions_price", "currency": "元"}
"""

HEDGES = ["可能", "大概", "也许", "probably", "maybe"]


def check_no_hedging(case, output, context):
    """Fail when the answer hedges instead of committing to a number."""
    found = [word for word in HEDGES if word in output]
    if found:
        return False, f"hedging words found: {found}"
    return True, "no hedging"


def check_mentions_price(case, output, context):
    currency = context["check"].get("currency", "元")
    ok = currency in output and any(ch.isdigit() for ch in output)
    return ok, "" if ok else f"no price in {currency} found"
