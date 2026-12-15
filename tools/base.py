"""Tool plugins: a tool is a name, a JSON schema and a function (args, context) -> text.

Drafted by the local Qwen3.5-35B from a spec, reviewed by Claude.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable


@dataclass(frozen=True)


class Context:
    workspace: Path  # the job's folder; file tools stay inside it
    # asks the owner to approve a command that changes the PC: (command, reason) -> final status
    # ('approved', 'denied', 'expired'); None where nobody can approve (tests, trials)
    approve: Callable[[str, str], str] | None = None
    log_auto: Callable[[str, str], None] | None = None  # records a command the policy ran without asking
    task: str = ""             # the job's task as given (for hand-offs)
    job_id: int | None = None
    flags: set[str] = field(default_factory=set)  # per-run markers, e.g. "web": web content was read


class ToolError(Exception):
    """A user-facing tool failure; its message goes back to the model."""


class FinalAnswer(Exception):
    """Raised by a tool whose output is the job's final answer (e.g. Claude took the task over)."""

    def __init__(self, text: str):
        super().__init__(text)
        self.text = text


@dataclass(frozen=True)


class Tool:
    name: str
    description: str
    parameters: dict
    run: Callable[[dict, Context], str]

    def schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters
            }
        }


class Registry:
    def __init__(self, tools: Iterable[Tool]):
        self._tools: dict[str, Tool] = {}
        for t in tools:
            if t.name in self._tools:
                raise ValueError(f"Duplicate tool name: {t.name}")
            self._tools[t.name] = t

    def names(self) -> list[str]:
        return list(self._tools.keys())

    def schemas(self) -> list[dict]:
        return [t.schema() for t in self._tools.values()]

    def call(self, name: str, arguments: dict | None, ctx: Context) -> str:
        """Run a tool; never raises: every failure becomes "error: ..." text for the model."""
        if name not in self._tools:
            return f"error: unknown tool '{name}' (available: {', '.join(sorted(self.names()))})"
        if arguments is None:
            return "error: arguments are not a JSON object"
        tool = self._tools[name]
        required = tool.parameters.get("required", [])
        for p in required:
            if p not in arguments:
                return f"error: missing argument '{p}'"
        try:
            return tool.run(arguments, ctx)
        except FinalAnswer:
            raise
        except ToolError as e:
            return f"error: {e}"
        except Exception as e:
            return f"error: {type(e).__name__}: {e}"
