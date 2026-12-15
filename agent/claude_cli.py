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
TIMEOUT_S = 1800.0  # estimate: a planned task with several local hand-offs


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


def build_command(prompt: str, mcp_config: Path | None, allowed_tools: tuple[str, ...] = (),
                  system: str = "", model: str = MODEL, builtin: tuple[str, ...] = ()) -> list[str]:
    """`builtin`: Claude Code's own tools to enable (e.g. WebSearch, WebFetch); none by default."""
    cmd = [claude_bin(), "-p", prompt, "--output-format", "json", "--model", model, "--tools", ",".join(builtin),
           "--strict-mcp-config", "--no-session-persistence"]
    if mcp_config is not None:
        cmd += ["--mcp-config", str(mcp_config)]
    if allowed_tools or builtin:
        cmd += ["--allowedTools", ",".join((*allowed_tools, *builtin))]
    if system:
        cmd += ["--append-system-prompt", system]
    return cmd


def parse_result(stdout: str) -> ClaudeResult:
    try:
        d = json.loads(stdout)
    except json.JSONDecodeError:
        return ClaudeResult(False, "", 0.0, 0, 0, 0, 0.0, f"not JSON: {stdout[:300]}")
    u = d.get("usage") or {}
    tokens_in = sum(int(u.get(k) or 0) for k in ("input_tokens", "cache_creation_input_tokens",
                                                 "cache_read_input_tokens"))
    text = d.get("result") or ""
    ok = not d.get("is_error") and d.get("subtype", "success") == "success" and bool(text.strip())
    return ClaudeResult(ok, text, float(d.get("total_cost_usd") or 0.0), tokens_in, int(u.get("output_tokens") or 0),
                        int(d.get("num_turns") or 0), (d.get("duration_ms") or 0) / 1000,
                        "" if ok else (text or d.get("subtype") or "error")[:500])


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
