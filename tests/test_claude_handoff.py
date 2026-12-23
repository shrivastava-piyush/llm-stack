import json

import pytest

from agent import audit, usage_guard as ug
from agent.claude_cli import ClaudeResult, build_command, parse_result
from agent.loop import run_agent
from tests.conftest import LLAMA_REPLY, FakeLlama
from tools.base import Context, FinalAnswer, Registry, Tool
from tools.escalate import HAND_TO_CLAUDE, hand_to_claude, mcp_config
from tools.registry import job_tools, local_tools

OK = ClaudeResult(True, "Plan done: answer 42.", 0.05, 1000, 200, 3, 12.0)


def test_build_and_parse():
    cmd = build_command("do x", None, ("mcp__a__b",), "be brief", model="sonnet")
    assert cmd[0].endswith("claude") and cmd[1:3] == ["-p", "do x"] and cmd[cmd.index("--tools") + 1] == ""
    assert "--strict-mcp-config" in cmd and cmd[cmd.index("--allowedTools") + 1] == "mcp__a__b"
    r = parse_result(json.dumps({"result": "pong", "is_error": False, "num_turns": 1, "duration_ms": 595,
                                 "total_cost_usd": 0.01, "usage": {"input_tokens": 2, "cache_read_input_tokens": 648,
                                 "cache_creation_input_tokens": 2621, "output_tokens": 4}}))
    assert (r.ok, r.text, r.input_tokens, r.output_tokens, r.duration_s) == (True, "pong", 3271, 4, 0.595)
    bad = parse_result(json.dumps({"result": "Claude usage limit reached", "is_error": True}))
    assert not bad.ok and "limit" in bad.error
    assert not parse_result("oops").ok


def test_usage_guard_loop_guard_and_limit_errors(tmp_path):
    con = audit.connect(tmp_path / "a.db")
    ug.init(con)
    assert ug.allowed(con, now=1e6) == (True, "")  # no usage report yet: allowed, the call brings one
    for i in range(ug.LOOP_PER_HOUR):
        ug.record(con, "t", OK, now=1e6 - i)
    ok, why = ug.allowed(con, now=1e6, owner_asked=True)
    assert not ok and why.startswith("loop guard")
    assert ug.allowed(con, now=1e6 + ug.HOUR_S + 1)[0]
    con2 = audit.connect(tmp_path / "b.db")
    ug.init(con2)
    ug.record(con2, "t", ClaudeResult(False, "", 0, 0, 0, 0, 0, "Claude usage limit reached"), now=1e6)
    assert ug.allowed(con2, now=1e6 + 60) == (False, "Claude reported its usage limit in the last hour")


def test_handoff_answers_or_falls_back(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "data.csv").write_text("x\n")
    ctx = Context(ws, task="design a backtest", job_id=5)
    seen = {}
    def fake(prompt, **kw):
        seen.update(prompt=prompt, **kw)
        return OK
    with pytest.raises(FinalAnswer) as e:
        hand_to_claude({"reason": "needs a plan"}, ctx, run=fake, audit_db=tmp_path / "a.db")
    assert e.value.text == "Plan done: answer 42."
    assert "design a backtest" in seen["prompt"] and "data.csv" in seen["prompt"] and "needs a plan" in seen["prompt"]
    cfg = json.loads(seen["mcp_config"].read_text())["mcpServers"]["local-agents"]
    assert cfg["args"] == ["-m", "agent.senior_mcp"] and cfg["env"]["LLM_JOB_ID"] == "5"
    assert seen["allowed_tools"] == ("mcp__local-agents__run_local_task",)
    failed = hand_to_claude({"reason": "r"}, ctx, run=lambda p, **kw: ClaudeResult(False, "", 0, 0, 0, 0, 0, "boom"),
                            audit_db=tmp_path / "a.db")
    assert failed.startswith("Claude failed (boom). Do the task yourself")


def test_handoff_blocked_by_guard(tmp_path, monkeypatch):
    monkeypatch.setattr(ug, "LOOP_PER_HOUR", 0)
    out = hand_to_claude({"reason": "r"}, Context(tmp_path, task="t"), run=None, audit_db=tmp_path / "a.db")
    assert out.startswith("Claude is not available (loop guard: 0 Claude calls in the last hour)")


def test_final_answer_ends_the_loop(backend, tmp_path):
    call = {"type": "function", "id": "h1", "function": {"name": "hand_to_claude", "arguments": '{"reason": "hard"}'}}
    FakeLlama.queue = [{**LLAMA_REPLY, "choices": [{"message": {"content": "", "tool_calls": [call]}}]}]
    def takes_over(args, ctx):
        raise FinalAnswer("Claude's answer")
    claude = Tool("hand_to_claude", "", HAND_TO_CLAUDE.parameters, takes_over)
    r = run_agent(backend, "hard task", Registry([claude]), Context(tmp_path, task="hard task"))
    assert (r.ok, r.answer, r.steps, r.tool_calls) == (True, "Claude's answer", 1, 1)
    assert len(FakeLlama.seen) == 1  # the local model was not called again


def test_tool_sets():
    assert "hand_to_claude" in job_tools().names() and "hand_to_claude" not in local_tools().names()
    assert {"python", "gpu_status", "run_command"} <= set(local_tools().names())


def test_builtin_web_tools_are_enabled_and_allowed():
    cmd = build_command("x", None, ("mcp__a__b",), builtin=("WebSearch", "WebFetch"))
    assert cmd[cmd.index("--tools") + 1] == "WebSearch,WebFetch"
    assert cmd[cmd.index("--allowedTools") + 1] == "mcp__a__b,WebSearch,WebFetch"
    assert build_command("x", None)[build_command("x", None).index("--tools") + 1] == ""  # none by default


def test_a_block_is_a_failure_even_if_the_result_looks_fine():
    lines = [{"type": "system", "subtype": "model_refusal_no_fallback", "original_model": "m",
              "api_refusal_category": "frontier_llm"}, {"type": "result", "subtype": "success", "result": "sorry"}]
    r = parse_result("\n".join(json.dumps(x) for x in lines))
    assert not r.ok and r.error == "m blocked this (LLM research)"


def test_a_local_only_job_never_reaches_claude(tmp_path):
    ctx = Context(tmp_path, task="secret idea", job_id=1)
    ctx.flags.add("local_only")
    called = []
    out = hand_to_claude({"reason": "r"}, ctx, run=lambda *a, **k: called.append(1), audit_db=tmp_path / "a.db")
    assert out.startswith("Claude is not used") and not called
