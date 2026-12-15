"""Which shell commands may run without the owner's yes (owner decision: low-risk runs, risky asks).

Fixed rules, no model judgement. A command is auto-run only if it is one simple command (no ; | & < > ` $ \\
or newlines: no chaining, pipes, redirects or substitutions) that matches a rule exactly:
- "read": read-only inspection (processes, disk, GPU, our services, docker state)
- "low":  reversible or regenerable changes (caches, unused docker data, restarting our own llm-* services)
Everything else is "ask".
"""
from __future__ import annotations

import re
import shlex
from pathlib import Path

UNSAFE_CHARS = set(";|&<>`$\\\n\r")
READ_ANY_ARGS = {"ps", "df", "du", "ls", "free", "uptime", "sensors", "lsblk", "date", "uname", "whoami", "id",
                 "nproc", "lscpu", "lsusb", "lspci"}
SYSTEMCTL_READ = {"status", "is-active", "is-enabled", "is-failed", "list-units", "list-timers", "show", "cat"}
DOCKER_READ = {"ps", "images", "info", "version", "inspect", "logs"}
JOURNAL_WRITE = ("--vacuum", "--rotate", "--flush", "--sync", "--relinquish", "--setup-keys")
CACHE_NAME = re.compile(r"[A-Za-z0-9._-]+")


def _cache_path(arg: str) -> bool:
    """~/.cache/<name>[/<more>] (also as $HOME spelled out), no '..', not the cache folder itself."""
    home = str(Path.home())
    for prefix in ("~/.cache/", f"{home}/.cache/"):
        if arg.startswith(prefix):
            parts = arg[len(prefix):].rstrip("/").split("/")
            return all(CACHE_NAME.fullmatch(p) and p not in (".", "..") for p in parts)
    return False


def classify(command: str) -> str:
    """'read', 'low' or 'ask'."""
    if any(c in UNSAFE_CHARS for c in command):
        return "ask"
    try:
        argv = shlex.split(command)
    except ValueError:
        return "ask"
    if not argv:
        return "ask"
    cmd, args = argv[0], argv[1:]
    if cmd in READ_ANY_ARGS:
        return "read"
    if cmd == "nvidia-smi":
        return "read" if all(a == "-q" or a.startswith(("--query", "--format", "-i")) or a.isdigit()
                             for a in args) else "ask"
    if cmd == "systemctl" and args[:1] == ["--user"] and len(args) >= 2:
        if args[1] in SYSTEMCTL_READ:
            return "read"
        if args[1] in ("restart", "start") and len(args) >= 3 and all(
                re.fullmatch(r"llm-[a-z0-9-]+(\.service)?", u) for u in args[2:]):
            return "low"
        return "ask"
    if cmd == "journalctl":
        return "read" if "--user" in args and not any(a.startswith(JOURNAL_WRITE) for a in args) else "ask"
    if cmd == "docker" and args:
        if args[0] in DOCKER_READ or args[:2] == ["system", "df"] or (args[0] == "stats" and "--no-stream" in args):
            return "read"
        if args[0] in ("builder", "container") and args[1:] in (["prune", "-f"], ["prune", "--force"]):
            return "low"
        if args[0] == "image" and args[1:] in (["prune", "-f"], ["prune", "--force"]):  # dangling only (no -a)
            return "low"
        return "ask"
    if cmd == "rm" and args:
        flags = [a for a in args if a.startswith("-")]
        paths = [a for a in args if not a.startswith("-")]
        if paths and all(f in ("-r", "-f", "-rf", "-fr", "-R", "-Rf") for f in flags) and all(map(_cache_path, paths)):
            return "low"
        return "ask"
    if argv in (["pip", "cache", "purge"], [".venv/bin/pip", "cache", "purge"], ["uv", "cache", "clean"],
                ["npm", "cache", "clean", "--force"]):
        return "low"
    return "ask"
