import json

from agent import audit
from agent.loop import run_agent, save_transcript
from tests.conftest import LLAMA_REPLY, FakeLlama
from tools.base import Context, Registry
from tools.files import FILE_TOOLS


def turn(content="", calls=()):
    msg = {"role": "assistant", "content": content}
    if calls:
        msg["tool_calls"] = [{"type": "function", **({"id": i} if i else {}),
                              "function": {"name": n, "arguments": a}} for i, n, a in calls]
    return {**LLAMA_REPLY, "choices": [{"message": msg}]}


def test_tool_call_then_answer(backend, tmp_path):
    (tmp_path / "in.txt").write_text("42")
    FakeLlama.queue = [turn(calls=[("c1", "read_file", '{"path": "in.txt"}'),
                                   ("", "nope", "{}")]),
                       turn("The value is 42.")]
    seen = []
    r = run_agent(backend, "read in.txt", Registry(FILE_TOOLS), Context(tmp_path),
                  on_tool=lambda n, a, out: seen.append((n, out)))
    assert (r.ok, r.answer, r.steps, r.tool_calls) == (True, "The value is 42.", 2, 2)
    assert seen[0] == ("read_file", "42") and seen[1][1].startswith("error: unknown tool 'nope'")
    # second request carries the assistant tool calls and both tool results, ids matched
    sent = FakeLlama.seen[1]["messages"]
    assert [m["role"] for m in sent] == ["system", "user", "assistant", "tool", "tool"]
    assert [c["id"] for c in sent[2]["tool_calls"]] == ["c1", "call_1_1"]
    assert [m["tool_call_id"] for m in sent[3:]] == ["c1", "call_1_1"]
    assert sent[3]["content"] == "42"
    assert FakeLlama.seen[0]["tools"][0]["function"]["name"] == "read_file"


def test_step_limit_and_empty_reply(backend, tmp_path):
    FakeLlama.reply = turn(calls=[("x", "list_files", "{}")])
    r = run_agent(backend, "loop forever", Registry(FILE_TOOLS), Context(tmp_path), max_steps=3)
    assert (r.ok, r.steps, r.tool_calls, r.answer) == (False, 3, 3, "no final answer after 3 steps")
    FakeLlama.queue = [turn("")]
    r = run_agent(backend, "t", Registry(FILE_TOOLS), Context(tmp_path), max_tokens=100)
    assert not r.ok and r.answer == "empty reply at step 1 (thinking used all 100 tokens)"


def test_audit_and_transcript(backend, tmp_path):
    con = audit.connect(tmp_path / "audit.db")
    FakeLlama.queue = [turn(calls=[("a", "write_file", '{"path": "o.txt", "content": "hi"}')]), turn("done")]
    ctx = Context(tmp_path)
    r = run_agent(backend, "write", Registry(FILE_TOOLS), ctx, audit_con=con, caller="job:7")
    assert (tmp_path / "o.txt").read_text() == "hi"
    assert con.execute("SELECT count(*), min(caller) FROM model_calls").fetchone() == (2, "job:7")
    save_transcript(r, ctx)
    saved = json.loads((tmp_path / ".agent/transcript.json").read_text())
    assert saved["ok"] and saved["answer"] == "done" and saved["messages"][-1]["content"] == "done"


def test_malformed_tool_call_is_retried_with_a_note(backend, tmp_path, monkeypatch):
    from agent import loop
    from agent.backends import BackendError
    calls = []
    real = loop.audit.audited_chat

    def flaky(con, caller, b, messages, **kw):
        calls.append(len(messages))
        if len(calls) == 1:
            raise BackendError('gpu: HTTP 500 b\'{"error":{"message":"Failed to parse tool call arguments as JSON"}}\'')
        return real(con, caller, b, messages, **kw)
    monkeypatch.setattr(loop.audit, "audited_chat", flaky)
    r = run_agent(backend, "t", Registry(FILE_TOOLS), Context(tmp_path))
    assert r.ok and r.answer == "hello" and calls == [2, 3]
    assert r.messages[2] == {"role": "user", "content": loop.BAD_CALL_NOTE}


def test_other_backend_errors_still_raise(tmp_path):
    import pytest
    from agent.backends import Backend, BackendError
    with pytest.raises(BackendError):
        run_agent(Backend("gpu", "http://127.0.0.1:9"), "t", Registry(FILE_TOOLS), Context(tmp_path))
