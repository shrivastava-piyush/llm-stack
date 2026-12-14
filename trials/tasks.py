"""Trial tasks (JSON files in trials/tasks/) and scoring of one model reply against a task.

A task expects either a text answer ({"answer": matcher}) or a first tool call
({"tool": name, "args": {arg: matcher}}). Matchers: contains, regex, number (+tol), one_of, any,
or a literal. Drafted by the local Qwen3.5-35B; reviewed, fixed and tested by Claude.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agent.backends import Reply

ALLOWED_PROFILES = {"finance", "research", "software", "experiment", "general"}


@dataclass(frozen=True)
class Task:
    id: str
    profile: str
    prompt: str
    expect: dict
    system: str = ""
    tools: tuple[dict, ...] = field(default_factory=tuple)

    @classmethod
    def from_dict(cls, d: dict) -> "Task":
        required_keys = {"id", "profile", "prompt", "expect"}
        if not required_keys.issubset(d):
            raise ValueError(f"Missing required keys in task dict: {required_keys - set(d)}")

        if d["profile"] not in ALLOWED_PROFILES:
            raise ValueError(f"Invalid profile: {d['profile']}")

        for t in d.get("tools", []):
            if t.get("type") != "function" or "name" not in t.get("function", {}):
                raise ValueError(f"task {d['id']}: tools must be OpenAI style "
                                 '{"type": "function", "function": {"name": ...}}')
        if ("answer" in d["expect"]) == ("tool" in d["expect"]):
            raise ValueError("expect must have exactly one of 'answer' or 'tool'")

        tools = tuple(d.get("tools", []))

        return cls(
            id=d["id"],
            profile=d["profile"],
            prompt=d["prompt"],
            expect=d["expect"],
            system=d.get("system", ""),
            tools=tools
        )


@dataclass(frozen=True)
class Score:
    task_id: str
    passed: bool
    tool_call_valid: bool | None
    detail: str


def _schema(tool: dict) -> dict:
    """Function schema of a tool: OpenAI style {"type": "function", "function": {...}} or bare."""
    return tool.get("function", tool)


def match(matcher: Any, value: Any) -> bool:
    if isinstance(matcher, dict):
        if "contains" in matcher:
            return matcher["contains"].lower() in str(value).lower()
        elif "regex" in matcher:
            return re.search(matcher["regex"], str(value), re.IGNORECASE) is not None
        elif "number" in matcher:
            target = matcher["number"]
            tol = matcher.get("tol", 1e-9)
            if isinstance(value, bool):
                return False
            if isinstance(value, (int, float)):
                return abs(value - target) <= tol
            if isinstance(value, str):
                found = re.findall(r"-?\d[\d,]*\.?\d*(?:[eE][-+]?\d+)?", value)
                if not found:
                    return False
                num_str = found[-1].replace(",", "")  # the LAST number is the answer
                try:
                    num_val = float(num_str)
                    return abs(num_val - target) <= tol
                except ValueError:
                    return False
            return False
        elif "one_of" in matcher:
            val_str = str(value).strip().lower()
            return any(str(x).strip().lower() == val_str for x in matcher["one_of"])
        elif "any" in matcher:
            return True
        raise ValueError(f"unknown matcher: {matcher}")  # a task-file mistake, not a model failure
    else:
        # Not a dict
        if isinstance(value, str) and isinstance(matcher, str):
            return value.strip().lower() == matcher.strip().lower()
        return value == matcher


def load_tasks(path: Path | str) -> list[Task]:
    """Tasks from one JSON file (a list) or every *.json in a directory, sorted; ids must be unique."""
    path = Path(path)
    tasks = []
    seen_ids = set()

    if path.is_file():
        files = [path]
    elif path.is_dir():
        files = sorted(path.glob("*.json"))
    else:
        raise ValueError(f"Path does not exist: {path}")

    for file_path in files:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if not isinstance(data, list):
            raise ValueError(f"File {file_path} must contain a list of task dicts")

        for item in data:
            task = Task.from_dict(item)
            if task.id in seen_ids:
                raise ValueError(f"Duplicate task id: {task.id}")
            seen_ids.add(task.id)
            tasks.append(task)

    return tasks


def score(task: Task, reply: Reply) -> Score:
    expect = task.expect
    task_id = task.id

    if "answer" in expect:
        if reply.tool_calls:
            return Score(task_id, False, None, "unexpected tool call")
        if match(expect["answer"], reply.text):
            return Score(task_id, True, None, "passed")
        return Score(task_id, False, None, f"no match: {reply.text[:80]}")

    elif "tool" in expect:
        expected_name = expect["tool"]
        expected_args = expect.get("args", {})

        if not reply.tool_calls:
            return Score(task_id, False, False, "no tool call")
        call = reply.tool_calls[0]
        schemas = {_schema(t).get("name"): _schema(t) for t in task.tools}
        if call.name not in schemas:
            return Score(task_id, False, False, f"wrong tool: {call.name}")
        if call.arguments is None:
            return Score(task_id, False, False, "invalid arguments JSON")
        required = schemas[call.name].get("parameters", {}).get("required", [])
        missing = sorted(set(required) - set(call.arguments))
        if missing:
            return Score(task_id, False, False, f"missing required: {', '.join(missing)}")
        if call.name != expected_name:
            return Score(task_id, False, True, f"wrong tool: {call.name}")
        for arg, matcher in expected_args.items():
            if arg not in call.arguments:
                return Score(task_id, False, True, f"missing arg: {arg}")
            if not match(matcher, call.arguments[arg]):
                return Score(task_id, False, True, f"arg {arg}: got {call.arguments[arg]!r}")
        return Score(task_id, True, True, "passed")

    else:
        # Should be caught by Task validation, but handle gracefully
        return Score(
            task_id=task_id,
            passed=False,
            tool_call_valid=None,
            detail="invalid expect format"
        )
