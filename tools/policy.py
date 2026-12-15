"""Which shell commands may run without the owner's yes (owner decision: low-risk runs, risky asks).

Fixed rules, no model judgement. A command is auto-run only if it is one simple command (no ; | & < > ` $ \\
or newlines: no chaining, pipes, redirects or substitutions) that matches a rule exactly:
- "read": read-only inspection (processes, disk, GPU, our services, docker state)
- "low":  reversible or regenerable changes (caches, unused docker data, restarting our own llm-* services)
Read-only pipelines are allowed: every part read-only or a text filter (find ... | sort | head), and
`2>/dev/null` (hiding error messages) is ignored. Everything else is "ask".
"""
from __future__ import annotations

import re
import shlex
from pathlib import Path

UNSAFE_CHARS = set(";|&<>`$\\\n\r")
FILTERS = {"head", "tail", "sort", "uniq", "wc", "grep", "cut", "tr", "column", "nl"}  # read stdin, print
FIND_ACTIONS = ("-delete", "-exec", "-execdir", "-ok", "-okdir", "-fprint", "-fprint0", "-fprintf", "-fls")
DEVNULL = "2>/dev/null"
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


def _filter(segment: str) -> bool:
    """A pipeline stage that only reads stdin and prints (no files written)."""
    if any(c in UNSAFE_CHARS for c in segment):
        return False
    try:
        argv = shlex.split(segment)
    except ValueError:
        return False
    if not argv or argv[0] not in FILTERS:
        return False
    return not (argv[0] == "sort" and any(a.startswith(("-o", "--output")) for a in argv[1:]))


def classify(command: str) -> str:
    """'read', 'low' or 'ask'."""
    command = command.replace(DEVNULL, " ")
    if "|" in command and "||" not in command:
        parts = command.split("|")
        if len(parts) > 1 and classify(parts[0]) == "read" and all(_filter(p) for p in parts[1:]):
            return "read"
        return "ask"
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
    if cmd == "find":
        return "ask" if any(a.startswith(FIND_ACTIONS) for a in args) else "read"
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
