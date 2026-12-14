"""Local model backends: llama-server's OpenAI-compatible chat API, stdlib only.

One `chat()` call = one model call; it returns the text plus token counts and timings,
which the audit log records (plan §7: every model call goes through one wrapper).
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass


@dataclass(frozen=True)
class Backend:
    name: str       # "gpu" or "cpu": which local agent
    base_url: str   # llama-server root, e.g. http://127.0.0.1:8080

    def health(self, timeout: float = 2.0) -> str:
        """'ok', 'loading', or 'down'."""
        try:
            with urllib.request.urlopen(f"{self.base_url}/health", timeout=timeout) as r:
                return "ok" if r.status == 200 else "down"
        except urllib.error.HTTPError as e:
            return "loading" if e.code == 503 else "down"
        except (urllib.error.URLError, OSError):
            return "down"


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict | None  # None = the model sent arguments that are not a JSON object
    raw_arguments: str
    id: str = ""  # echoed back as tool_call_id with the tool's result


@dataclass(frozen=True)
class Reply:
    text: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    latency_s: float
    gen_tps: float | None  # decode speed reported by llama-server
    tool_calls: tuple[ToolCall, ...] = ()

    @property
    def empty(self) -> bool:
        """No answer text and no tool call: usually thinking used the whole max_tokens."""
        return not self.text.strip() and not self.tool_calls

    def footer(self) -> str:
        speed = f", {self.gen_tps:.0f} tok/s" if self.gen_tps else ""
        return (f"[{self.model}: {self.prompt_tokens} in ({self.cached_tokens} cached), "
                f"{self.completion_tokens} out, {self.latency_s:.1f} s{speed}]")


class BackendError(RuntimeError):
    pass


def default_backends() -> dict[str, Backend]:
    return {
        "gpu": Backend("gpu", os.environ.get("LLM_GPU_URL", "http://127.0.0.1:8080")),
        "cpu": Backend("cpu", os.environ.get("LLM_CPU_URL", "http://127.0.0.1:8081")),
    }


def parse_tool_call(call: dict) -> ToolCall:
    fn = call.get("function", {})
    raw = fn.get("arguments") or ""
    try:
        args = json.loads(raw) if isinstance(raw, str) else raw
    except json.JSONDecodeError:
        args = None
    return ToolCall(fn.get("name", ""), args if isinstance(args, dict) else None,
                    raw if isinstance(raw, str) else json.dumps(raw), call.get("id") or "")


def parse_reply(body: dict, latency_s: float) -> Reply:
    msg = body["choices"][0]["message"]
    usage = body.get("usage", {})
    timings = body.get("timings", {})
    cached = usage.get("prompt_tokens_details", {}).get("cached_tokens", timings.get("cache_n", 0))
    return Reply(text=msg.get("content") or "", model=body.get("model", "?"),
                 prompt_tokens=int(usage.get("prompt_tokens", 0)),
                 completion_tokens=int(usage.get("completion_tokens", 0)),
                 cached_tokens=int(cached or 0), latency_s=latency_s,
                 gen_tps=timings.get("predicted_per_second"),
                 tool_calls=tuple(parse_tool_call(c) for c in msg.get("tool_calls") or ()))


def chat(backend: Backend, messages: list[dict], max_tokens: int = 2048,
         temperature: float = 0.2, timeout: float = 900.0, tools: list[dict] | None = None) -> Reply:
    """One chat completion. `tools`: OpenAI-style function schemas (needs llama-server --jinja)."""
    body = {"messages": messages, "max_tokens": max_tokens, "temperature": temperature}
    if tools:
        body["tools"] = tools
    payload = json.dumps(body).encode()
    req = urllib.request.Request(f"{backend.base_url}/v1/chat/completions", data=payload,
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = json.load(r)
    except urllib.error.HTTPError as e:
        raise BackendError(f"{backend.name}: HTTP {e.code} {e.read()[:300]!r}") from e
    except (urllib.error.URLError, OSError) as e:
        raise BackendError(f"{backend.name}: unreachable ({e})") from e
    return parse_reply(body, time.monotonic() - t0)
