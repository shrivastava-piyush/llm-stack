"""Claude as the senior agent, through the Claude Code CLI (`claude -p`, the owner's subscription).

Claude gets no built-in tools (no shell, no files): only the MCP tools named in `allowed_tools`, from an
MCP config written per call (agent/senior_mcp.py: hand work back to the local agents). Every call is
counted by the usage guard (agent/usage_guard.py) before and after.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

MODEL = os.environ.get("LLM_CLAUDE_MODEL", "sonnet")


def claude_bin() -> str:
    """The claude CLI by absolute path: systemd services do not have ~/.local/bin on PATH (that is why the
    hand-off silently never ran from the worker until 2026-12-15)."""
    found = os.environ.get("LLM_CLAUDE_BIN") or shutil.which("claude")
    if found:
        return found
    local = Path.home() / ".local/bin/claude"
    return str(local) if local.exists() else "claude"


@dataclass(frozen=True)
class Refusal:
    """Claude's safeguards stopped a request (stop_reason "refusal"), as Claude Code reports it."""
    model: str
    category: str          # "frontier_llm" (LLM research), "cyber", "bio", ...; "" when not given
    fallback: str = ""     # the Claude model that answered instead, if any

    def __str__(self) -> str:
        return f"{self.model} blocked this ({CATEGORIES.get(self.category, self.category) or 'no reason given'})"


CATEGORIES = {"frontier_llm": "LLM research"}


def parse_refusal(e: dict) -> Refusal | None:
    """Fields: SDKModelRefusal(No)FallbackMessage in the Claude Agent SDK. A helper's own fallback ("local")
    and the later notes about the same switch do not count."""
    kind = e.get("subtype") if e.get("type") == "system" else None
    if kind == "model_refusal_no_fallback":
        return Refusal(str(e.get("original_model") or "Claude"), str(e.get("api_refusal_category") or ""))
    if kind == "model_refusal_fallback" and e.get("direction") == "retry" and e.get("scope") != "local":
        return Refusal(str(e.get("original_model") or "Claude"), str(e.get("api_refusal_category") or ""),
                       str(e.get("fallback_model") or "another model"))
    return None


TIMEOUT_S = 1800.0  # estimate: a planned task with several local hand-offs


@dataclass(frozen=True)
class Limits:
    """The subscription's real usage, as Claude reports it on every call (rate_limit_event): fractions 0-1 of
    the rolling 5-hour window and of the 7-day window, with their reset times (epoch seconds)."""
    five_hour: float
    five_hour_reset: float
    week: float
    week_reset: float
    status: str = "allowed"   # "rejected": the subscription refused the call


def parse_limits(event: dict) -> Limits | None:
    info = event.get("rate_limit_info") or {}
    w = info.get("unifiedWindows") or {}
    five, week = w.get("five_hour") or {}, w.get("seven_day") or {}
    if "utilization" not in five or "utilization" not in week:
        return None
    return Limits(float(five["utilization"]), float(five.get("resetsAt") or 0), float(week["utilization"]),
                  float(week.get("resetsAt") or 0), str(info.get("status") or "allowed"))


@dataclass(frozen=True)
class ClaudeResult:
    ok: bool
    text: str
    cost_usd: float      # the CLI's own estimate (subscription use, not billed)
    input_tokens: int    # incl. cache reads/writes
    output_tokens: int
    turns: int
    duration_s: float
    error: str = ""
    limits: Limits | None = None   # the subscription's usage after this call, when reported


def build_command(prompt: str, mcp_config: Path | None, allowed_tools: tuple[str, ...] = (),
                  system: str = "", model: str = MODEL, builtin: tuple[str, ...] = ()) -> list[str]:
    """`builtin`: Claude Code's own tools to enable (e.g. WebSearch, WebFetch); none by default."""
    cmd = [claude_bin(), "-p", prompt, "--output-format", "stream-json", "--verbose", "--model", model, "--tools", ",".join(builtin),
           "--strict-mcp-config", "--no-session-persistence"]
    if mcp_config is not None:
        cmd += ["--mcp-config", str(mcp_config)]
    if allowed_tools or builtin:
        cmd += ["--allowedTools", ",".join((*allowed_tools, *builtin))]
    if system:
        cmd += ["--append-system-prompt", system]
    return cmd


def parse_result(stdout: str) -> ClaudeResult:
    """The CLI's stream-json lines (or one JSON object): the final "result" event plus the last usage report."""
    events = []
    for line in stdout.splitlines():
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(e, dict):
            events.append(e)
    results = [e for e in events if e.get("type", "result") == "result"]
    if not results:
        return ClaudeResult(False, "", 0.0, 0, 0, 0, 0.0, f"no result from claude: {stdout[:300]}")
    limits = None
    for e in events:
        if e.get("type") == "rate_limit_event":
            limits = parse_limits(e) or limits
    d = results[-1]
    u = d.get("usage") or {}
    tokens_in = sum(int(u.get(k) or 0) for k in ("input_tokens", "cache_creation_input_tokens",
                                                 "cache_read_input_tokens"))
    text = d.get("result") or ""
    blocked = next((r for r in map(parse_refusal, events) if r and not r.fallback), None)
    if blocked:
        d = {**d, "is_error": True}
        text = str(blocked)
    ok = not d.get("is_error") and d.get("subtype", "success") == "success" and bool(text.strip())
    return ClaudeResult(ok, text, float(d.get("total_cost_usd") or 0.0), tokens_in, int(u.get("output_tokens") or 0),
                        int(d.get("num_turns") or 0), (d.get("duration_ms") or 0) / 1000,
                        "" if ok else (text or d.get("subtype") or "error")[:500], limits)


def run_claude(prompt: str, mcp_config: Path | None = None, allowed_tools: tuple[str, ...] = (),
               system: str = "", cwd: Path | None = None, timeout_s: float = TIMEOUT_S,
               builtin: tuple[str, ...] = ()) -> ClaudeResult:
    try:
        p = subprocess.run(build_command(prompt, mcp_config, allowed_tools, system, builtin=builtin), capture_output=True,
                           text=True, timeout=timeout_s, cwd=cwd, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return ClaudeResult(False, "", 0.0, 0, 0, 0, timeout_s, f"timeout after {timeout_s:.0f} s")
    except OSError as e:
        return ClaudeResult(False, "", 0.0, 0, 0, 0, 0.0, f"claude CLI not runnable: {e}")
    r = parse_result(p.stdout)
    if not r.ok and p.returncode and not r.error:
        return ClaudeResult(False, "", 0.0, 0, 0, 0, 0.0, p.stderr[:500])
    return r
