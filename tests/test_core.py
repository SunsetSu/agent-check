import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_check.core import evaluate_case, run_with_answers, run_with_command, summarize


def test_contains_and_not_contains():
    case = {"id": "a", "checks": [
        {"type": "contains", "value": "上海"},
        {"type": "not_contains", "value": "北京"},
    ]}
    assert evaluate_case(case, "工作地点在上海").passed
    assert not evaluate_case(case, "工作地点在北京").passed


def test_json_keys_and_numeric_tolerance():
    case = {"id": "b", "checks": [{"type": "json_keys", "value": ["total", "currency"]}]}
    assert evaluate_case(case, '{"total": 1280, "currency": "CNY"}').passed
    assert not evaluate_case(case, '{"total": 1280}').passed

    case2 = {"id": "c", "checks": [
        {"type": "numeric_tolerance", "expected": 1280, "tolerance": 1},
    ]}
    assert evaluate_case(case2, "测算总价为 1280.5 元").passed
    assert not evaluate_case(case2, "测算总价为 999 元").passed


def test_latency_and_missing_answer():
    cases = [
        {"id": "slow", "checks": [{"type": "max_latency_ms", "value": 1000}]},
        {"id": "missing", "checks": [{"type": "contains", "value": "x"}]},
    ]
    results = run_with_answers(cases, [{"id": "slow", "output": "ok", "latency_ms": 2500}])
    assert not results[0].passed
    assert not results[1].passed and results[1].error
    assert summarize(results)["pass_rate"] == 0.0


def test_run_with_command():
    cases = [{"id": "echo", "input": "hello agent", "checks": [
        {"type": "contains", "value": "hello"},
        {"type": "max_latency_ms", "value": 10000},
    ]}]
    results = run_with_command(cases, "cat")
    assert results[0].passed
    assert results[0].latency_ms is not None
