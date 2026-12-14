import json

from agent import audit
from agent.backends import Backend
from tests.conftest import LLAMA_REPLY, FakeLlama
from trials.runner import Rate, select, render_markdown, run_suite, scorecard, write_run
from trials.tasks import Task

PRICE = {"type": "function", "function": {"name": "get_price", "parameters": {
    "type": "object", "properties": {"ticker": {"type": "string"}}, "required": ["ticker"]}}}
ANSWER = Task.from_dict({"id": "a1", "profile": "general", "prompt": "say hello", "expect": {"answer": {"contains": "hello"}}})
WRONG = Task.from_dict({"id": "a2", "profile": "research", "prompt": "say bye", "expect": {"answer": {"contains": "bye"}}})
TOOL = Task.from_dict({"id": "t1", "profile": "finance", "prompt": "price?", "tools": [PRICE],
                       "expect": {"tool": "get_price", "args": {"ticker": "SPY"}}})
DOWN = Backend("gpu", "http://127.0.0.1:9")


def test_rate():
    assert Rate(0, 0).value == 0.0 and Rate(3, 4).value == 0.75
    lo, hi = Rate(3, 4).ci
    assert 0 < lo < 0.75 < hi < 1


def test_run_suite_and_scorecard(backend):
    results = run_suite([ANSWER, WRONG, TOOL], backend, repeats=2)
    assert [(r.task_id, r.repeat) for r in results] == [("a1", 0), ("a2", 0), ("t1", 0), ("a1", 1), ("a2", 1), ("t1", 1)]
    assert FakeLlama.seen[0]["temperature"] == 0.0 and "tools" in FakeLlama.seen[2]
    card = scorecard(results)
    assert card["answer_correct"] == Rate(2, 4)           # "hello" passes, "bye" fails
    assert card["tool_call_valid"] == Rate(0, 2)          # fake model never calls the tool
    assert card["by_profile"]["finance"] == Rate(0, 2)
    assert card["passes_bar"] is False and card["median_gen_tps"] == 150.0
    assert len(card["failures"]) == 4


def test_bar_ignores_empty_rates(backend):
    card = scorecard(run_suite([ANSWER], backend))
    assert card["tool_call_valid"].n == 0 and card["passes_bar"] is True


def test_backend_down_is_a_failed_result():
    (r,) = run_suite([TOOL], DOWN)
    assert not r.passed and r.tool_call_valid is False and r.detail.startswith("backend error")


def test_write_run(backend, tmp_path):
    results = run_suite([ANSWER, TOOL], backend)
    card = scorecard(results)
    config = {"name": "fake", "agent": "gpu"}
    md = render_markdown(card, config)
    assert "fake" in md and "FAIL" in md
    d = write_run(results, card, config, tmp_path)
    assert d.parent == tmp_path and d.name.endswith("-fake")
    assert len((d / "results.jsonl").read_text().splitlines()) == 2
    saved = json.loads((d / "scorecard.json").read_text())
    assert saved["answer_correct"]["k"] == 1 and saved["answer_correct"]["n"] == 1
    assert json.loads((d / "config.json").read_text()) == config and (d / "scorecard.md").exists()


def test_trial_calls_are_audited(backend, tmp_path):
    con = audit.connect(tmp_path / "a.db")
    run_suite([ANSWER, TOOL], backend, audit_con=con, caller="trial:x")
    run_suite([TOOL], DOWN, audit_con=con, caller="trial:x")
    rows = con.execute("SELECT caller, backend, ok FROM model_calls ORDER BY id").fetchall()
    assert rows == [("trial:x", "gpu", 1), ("trial:x", "gpu", 1), ("trial:x", "gpu", 0)]


def test_markdown_shows_gpu_line_when_present(backend):
    card = scorecard(run_suite([ANSWER], backend))
    assert "GPU:" not in render_markdown(card, {"name": "x"})
    card["gpu"] = {"max_temp_c": 61, "mean_power_w": 190, "energy_wh": 2.5, "wh_per_result": 0.5, "max_mem_mib": 23552}
    assert "GPU: max 61 C, mean 190 W, 2.5 Wh (0.50 Wh per task), max VRAM 23.0 GiB" in render_markdown(card, {"name": "x"})


def test_select_by_glob():
    tasks = [ANSWER, WRONG, TOOL]
    assert select(tasks, None) == tasks
    assert [t.id for t in select(tasks, ["a*"])] == ["a1", "a2"]
    assert [t.id for t in select(tasks, ["t1", "a2"])] == ["a2", "t1"]
