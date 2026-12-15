"""Tools that act on the PC itself, as the owner's user (no sudo).

- disk_usage: read-only, runs freely.
- run_command: any shell command. Read-only and low-risk ones (tools/policy.py) run at once and are logged;
  everything else only after the owner approves the exact text in chat (Context.approve).
  Model output can be steered by the data it reads, so the owner's yes is the guard for risky commands.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

from tools.base import Context, Tool, ToolError
from tools.policy import classify
from tools.sandbox import clip

COMMAND_TIMEOUT_S = 300.0  # estimate: long enough for a cleanup, short enough not to hang a job
MAX_COMMAND_CHARS = 2000


def parse_du(text: str, top: int) -> list[tuple[int, str]]:
    """`du -k` lines -> the `top` largest (KiB, path), largest first."""
    rows = []
    for line in text.splitlines():
        size, _, path = line.partition("\t")
        if size.isdigit():
            rows.append((int(size), path))
    return sorted(rows, key=lambda r: (-r[0], r[1]))[:top]  # largest first; ties by path


def human(kib: int) -> str:
    for unit, scale in (("GiB", 2**20), ("MiB", 2**10)):
        if kib >= scale:
            return f"{kib / scale:.1f} {unit}"
    return f"{kib} KiB"


def disk_usage(args: dict, ctx: Context) -> str:
    path = Path(args.get("path") or Path.home()).expanduser()
    if not path.is_dir():
        raise ToolError(f"not a directory: {path}")
    p = subprocess.run(["du", "-x", "-k", "--max-depth=1", "--", str(path)], capture_output=True, text=True,
                       timeout=COMMAND_TIMEOUT_S)  # partial output is fine (unreadable folders are skipped)
    rows = parse_du(p.stdout, top=int(args.get("top") or 15))
    if not rows:
        raise ToolError(f"du gave no output: {p.stderr[:200]}")
    return "\n".join(f"{human(k):>10}  {d}" for k, d in rows)


def run_command(args: dict, ctx: Context) -> str:
    command, reason = args.get("command"), args.get("reason")
    if not isinstance(command, str) or not command.strip():
        raise ToolError("command must be a non-empty string")
    if len(command) > MAX_COMMAND_CHARS:
        raise ToolError(f"command longer than {MAX_COMMAND_CHARS} characters")
    kind = classify(command)
    if kind == "low" and "web" in ctx.flags:  # after web content, changes need the owner (prompt injection)
        kind = "ask"
    if kind == "ask":
        if ctx.approve is None:
            raise ToolError("no owner available to approve commands here")
        status = ctx.approve(command, str(reason or "(no reason given)"))
        if status != "approved":
            return f"not run: the owner's answer was '{status}'. Do not retry the same command unless asked."
    elif ctx.log_auto is not None:
        ctx.log_auto(command, f"{kind}: {reason or ''}".strip())
    try:
        p = subprocess.run(["bash", "-c", command], cwd=Path.home(), capture_output=True, text=True,
                           timeout=COMMAND_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return f"timeout after {COMMAND_TIMEOUT_S:.0f} s"
    out = (p.stdout + p.stderr).strip()
    return f"exit {p.returncode}\n{clip(out)}" if out else f"exit {p.returncode} (no output)"


HOST_TOOLS = [
    Tool("disk_usage", "Read-only: the largest folders under a path on this PC (default: home folder). "
         "Use it to find what takes disk space before proposing a cleanup.",
         {"type": "object", "properties": {"path": {"type": "string", "description": "folder, e.g. ~/.cache"},
                                           "top": {"type": "integer", "description": "how many (default 15)"}},
          "required": []}, disk_usage),
    Tool("run_command", "Run one bash command on this PC as the owner's user (no sudo). Simple read-only "
         "commands (ps, df, du, ls, nvidia-smi, systemctl --user status, docker ps) and low-risk cleanups "
         "(rm -rf ~/.cache/<name>, pip cache purge, docker image/builder prune -f, systemctl --user restart "
         "llm-*) run at once; anything else waits for the owner's yes in chat, so make it precise and explain "
         "why in `reason`. Never use it to run code or tests you wrote: use the python tool (sandbox).",
         {"type": "object", "properties": {"command": {"type": "string"},
                                           "reason": {"type": "string", "description": "one line for the owner"}},
          "required": ["command", "reason"]}, run_command),
]
