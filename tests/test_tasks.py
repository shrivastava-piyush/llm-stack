import json

import pytest

from agent.backends import Reply, ToolCall
from trials.tasks import Task, load_tasks, match, score

PRICE = {"type": "function", "function": {"name": "get_price", "parameters": {
    "type": "object", "properties": {"ticker": {"type": "string"}, "days": {"type": "integer"}},
    "required": ["ticker"]}}}


def reply(text="", calls=()):
    return Reply(text, "m", 0, 0, 0, 0.0, None, tuple(calls))


def call(name, args):
    return ToolCall(name, args, json.dumps(args) if args is not None else "{bad")


def test_matchers():
    assert match({"contains": "Paris"}, "the capital is paris.")
    assert match({"regex": r"\bok\b"}, "OK then") and not match({"regex": r"\bok\b"}, "token")
    assert match({"number": 1234.5}, "total: 1,234.5 USD")
    assert match({"number": 3, "tol": 0.01}, "first 7, then 3.004")      # last number counts
    assert not match({"number": 3}, "no digits") and match({"number": -2}, -2)
    assert not match({"number": 1}, True)                                  # bools are not numbers
    assert match({"one_of": ["Yes", "y"]}, " YES ") and match({"any": True}, None)
    assert match("AAPL", " aapl ") and match(5, 5) and not match(5, "5x")
    with pytest.raises(ValueError):
        match({"fuzzy": "x"}, "x")


def test_answer_task():
    t = Task.from_dict({"id": "a", "profile": "general", "prompt": "2+2?", "expect": {"answer": {"number": 4}}})
    assert score(t, reply("It is 4.")).passed
    s = score(t, reply("It is 4.", [call("get_price", {"ticker": "X"})]))
    assert not s.passed and "unexpected tool call" in s.detail and s.tool_call_valid is None


def test_tool_task():
    t = Task.from_dict({"id": "t", "profile": "finance", "prompt": "price of apple", "tools": [PRICE],
                        "expect": {"tool": "get_price", "args": {"ticker": "AAPL"}}})
    ok = score(t, reply(calls=[call("get_price", {"ticker": "aapl"})]))
    assert ok.passed and ok.tool_call_valid
    assert score(t, reply("no")).detail == "no tool call"
    bad_json = score(t, reply(calls=[call("get_price", None)]))
    assert not bad_json.tool_call_valid and "invalid" in bad_json.detail
    missing = score(t, reply(calls=[call("get_price", {"days": 3})]))
    assert not missing.tool_call_valid and "ticker" in missing.detail
    wrong_arg = score(t, reply(calls=[call("get_price", {"ticker": "MSFT"})]))
    assert wrong_arg.tool_call_valid and not wrong_arg.passed
    unknown = score(t, reply(calls=[call("sell_all", {"ticker": "AAPL"})]))
    assert not unknown.tool_call_valid and not unknown.passed


def test_task_validation_and_loading(tmp_path):
    with pytest.raises(ValueError):
        Task.from_dict({"id": "x", "profile": "cooking", "prompt": "p", "expect": {"answer": 1}})
    with pytest.raises(ValueError):
        Task.from_dict({"id": "x", "profile": "general", "prompt": "p", "expect": {"answer": 1, "tool": "f"}})
    with pytest.raises(ValueError):  # bare function schema: llama-server rejects it
        Task.from_dict({"id": "x", "profile": "general", "prompt": "p", "expect": {"answer": 1},
                        "tools": [PRICE["function"]]})
    a = {"id": "a", "profile": "general", "prompt": "p", "expect": {"answer": 1}}
    (tmp_path / "1.json").write_text(json.dumps([a]))
    (tmp_path / "2.json").write_text(json.dumps([{**a, "id": "b"}]))
    assert [t.id for t in load_tasks(tmp_path)] == ["a", "b"]
    (tmp_path / "3.json").write_text(json.dumps([a]))
    with pytest.raises(ValueError):
        load_tasks(tmp_path)
