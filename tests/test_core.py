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


def test_similarity_check():
    from agent_check.core import text_similarity

    assert text_similarity("工作地点在上海", "工作地点在上海") == 1.0
    assert text_similarity("工作地点在上海", "完全无关的内容xyz") < 0.3
    case = {"id": "sim", "expected": "该岗位的工作地点在上海，薪资面议",
            "checks": [{"type": "similarity", "threshold": 0.5}]}
    assert evaluate_case(case, "岗位工作地点在上海，薪资面议").passed
    assert not evaluate_case(case, "今天天气不错").passed


def test_cost_tracking():
    from agent_check.core import Pricing

    pricing = Pricing(input_per_1k=0.001, output_per_1k=0.002)
    cases = [{"id": "a", "checks": [{"type": "contains", "value": "ok"}]}]
    answers = [{"id": "a", "output": "ok", "prompt_tokens": 1000, "completion_tokens": 500}]
    results = run_with_answers(cases, answers, pricing=pricing)
    assert results[0].cost == 0.002
    summary = summarize(results)
    assert summary["total_tokens"] == 1500
    assert summary["total_cost"] == 0.002


def test_llm_judge_with_fake_judge():
    def fake_judge(case, output, check):
        return ("上海" in output), "judge: mentions Shanghai" if "上海" in output else "judge: missing"

    case = {"id": "j", "input": "岗位在哪", "checks": [
        {"type": "llm_judge", "rubric": "回答必须指出工作地点在上海"}]}
    assert evaluate_case(case, "在上海", judge=fake_judge).passed
    assert not evaluate_case(case, "在北京", judge=fake_judge).passed
    # Without a judge configured the check fails loudly instead of passing silently.
    assert not evaluate_case(case, "在上海").passed


def test_baseline_comparison():
    from agent_check.compare import compare_to_baseline

    cases = [
        {"id": "keep", "checks": [{"type": "contains", "value": "x"}]},
        {"id": "regress", "checks": [{"type": "contains", "value": "x"}]},
        {"id": "improve", "checks": [{"type": "contains", "value": "x"}]},
    ]
    answers = [
        {"id": "keep", "output": "x"},
        {"id": "regress", "output": "nope"},
        {"id": "improve", "output": "x"},
    ]
    results = run_with_answers(cases, answers)
    comparison = compare_to_baseline(
        results, {"keep": True, "regress": True, "improve": False, "gone": True}
    )
    assert comparison["regressed"] == ["regress"]
    assert comparison["improved"] == ["improve"]
    assert comparison["removed_cases"] == ["gone"]


def test_embedding_similarity_with_fake_embedder():
    def fake_embedder(text):
        return [1.0, 0.0] if "上海" in text else [0.0, 1.0]

    case = {"id": "emb", "expected": "工作地点在上海",
            "checks": [{"type": "embedding_similarity", "threshold": 0.8}]}
    assert evaluate_case(case, "岗位在上海", embedder=fake_embedder).passed
    assert not evaluate_case(case, "岗位在北京", embedder=fake_embedder).passed
    assert not evaluate_case(case, "岗位在上海").passed  # no embedder -> loud failure


def test_case_messages_multiturn():
    from agent_check.core import case_messages

    case = {"messages": [{"role": "user", "content": "去上海"},
                         {"role": "assistant", "content": "好的"},
                         {"role": "user", "content": "去哪"}]}
    messages = case_messages(case, system_prompt="sys")
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert case_messages({"input": "hi"}) == [{"role": "user", "content": "hi"}]


def test_judge_calibration():
    from agent_check.http_runner import calibrate_judge

    def judge(case, output, check):
        return ("上海" in output), "fake"

    result = calibrate_judge(judge, [
        {"input": "在哪", "output": "在上海", "rubric": "指出上海", "expected_passed": True},
        {"input": "在哪", "output": "在北京", "rubric": "指出上海", "expected_passed": False},
        {"input": "在哪", "output": "在上海", "rubric": "指出上海", "expected_passed": False},
    ])
    assert result["agreed"] == 2
    assert len(result["disagreements"]) == 1
