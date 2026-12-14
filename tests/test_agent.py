import pytest

import sqlite3

from agent import audit, jobs
from agent.backends import Backend, BackendError, ToolCall, chat, parse_reply
from agent.mcp_server import ask, build_server, job_report, status, submit
from tests.conftest import LLAMA_REPLY, FakeLlama


@pytest.fixture
def con(tmp_path):
    return audit.connect(tmp_path / "audit.db")


DOWN = Backend("cpu", "http://127.0.0.1:9")  # discard port: nothing listens


def test_parse_reply_ignores_reasoning():
    r = parse_reply(LLAMA_REPLY, 1.5)
    assert (r.text, r.prompt_tokens, r.completion_tokens, r.cached_tokens) == ("hello", 12, 3, 4)
    assert r.gen_tps == 150.0 and "150 tok/s" in r.footer()


def test_chat_round_trip(backend):
    r = chat(backend, [{"role": "user", "content": "hi"}], max_tokens=7)
    assert r.text == "hello"
    assert FakeLlama.seen[0]["max_tokens"] == 7
    assert backend.health() == "ok" and DOWN.health() == "down"


def test_chat_unreachable_raises():
    with pytest.raises(BackendError):
        chat(DOWN, [{"role": "user", "content": "hi"}], timeout=2)


def test_ask_logs_success_and_failure(backend, con):
    backends = {"gpu": backend, "cpu": DOWN}
    out = ask(backends, con, "hi", system="be brief")
    assert out.startswith("hello") and "12 in" in out
    assert FakeLlama.seen[0]["messages"][0] == {"role": "system", "content": "be brief"}
    assert ask(backends, con, "hi", agent="cpu").startswith("error:")
    assert ask(backends, con, "hi", agent="tpu").startswith("error: unknown agent")
    rows = con.execute("SELECT backend, ok, prompt_tokens FROM model_calls ORDER BY id").fetchall()
    assert rows == [("gpu", 1, 12), ("cpu", 0, None)]
    assert audit.totals(con)["gpu"] == (1, 12, 3)


def test_status(backend, con):
    ask({"gpu": backend}, con, "hi")
    s = status({"gpu": backend, "cpu": DOWN}, con)
    assert "gpu: ok" in s and "cpu: down" in s and "today gpu: 1 calls" in s


def test_submit_and_job_report(tmp_path):
    con = sqlite3.connect(tmp_path / "jobs.db")
    jobs.init(con)
    assert submit(con, "summarize", agent="cpu") == "job 1 queued for cpu"
    assert submit(con, "x", agent="tpu").startswith("error:")
    assert job_report(con, 1) == "job 1 [cpu] queued, attempts 0"
    jobs.claim(con, "cpu")
    jobs.finish(con, 1, "the summary")
    assert job_report(con, 1).endswith("\n\nthe summary")
    assert job_report(con, 99) == "error: no job 99"


def test_server_builds(backend, tmp_path):
    assert build_server({"gpu": backend}, tmp_path / "a.db", tmp_path / "j.db") is not None


def test_ask_reports_empty_reply(backend, con):
    FakeLlama.reply = {**LLAMA_REPLY, "choices": [{"message": {"content": "  "}}]}
    assert ask({"gpu": backend}, con, "hi").startswith("error: empty reply")


def test_parse_tool_calls_valid_and_invalid():
    body = {**LLAMA_REPLY, "choices": [{"message": {"content": None, "tool_calls": [
        {"type": "function", "id": "call_1", "function": {"name": "get_price", "arguments": '{"ticker": "SPY"}'}},
        {"type": "function", "function": {"name": "get_price", "arguments": '{"ticker": '}},
        {"type": "function", "function": {"name": "f", "arguments": '[1, 2]'}}]}}]}
    r = parse_reply(body, 0.1)
    assert r.tool_calls[0] == ToolCall("get_price", {"ticker": "SPY"}, '{"ticker": "SPY"}', "call_1")
    assert r.tool_calls[1].id == ""
    assert r.tool_calls[1].arguments is None and r.tool_calls[2].arguments is None
    assert r.text == "" and not r.empty


def test_chat_sends_tools_only_when_given(backend):
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
    chat(backend, [{"role": "user", "content": "hi"}])
    chat(backend, [{"role": "user", "content": "hi"}], tools=tools)
    assert "tools" not in FakeLlama.seen[0] and FakeLlama.seen[1]["tools"] == tools
