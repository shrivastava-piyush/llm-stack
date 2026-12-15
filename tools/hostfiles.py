"""Deleting and editing the owner's files, made reversible so ordinary ones need no approval.

Owner decision: small edits and deleting unimportant files should not need a yes. Every delete moves the
file to a trash folder and every edit keeps a copy of the original there first, so nothing is lost at once.
The trash is emptied after TRASH_DAYS (or on the owner's "empty trash"). Protected places always ask:
this system's data and code, hidden config in home, and anything outside home.
"""
from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

from tools.base import Context, Tool, ToolError

TRASH = Path(os.environ.get("LLM_TRASH", Path.home() / ".local/share/llm-trash"))
TRASH_DAYS = 7          # estimate: long enough to notice a mistake
MAX_EDIT_CHARS = 200_000
SYSTEM_DIRS = ("llm-data", "llm-stack")  # this system's data (models, databases, secrets) and code


def protected(path: Path, home: Path | None = None) -> bool:
    """True if changing `path` must ask the owner."""
    home = (home or Path.home()).resolve()
    p = path.resolve()
    if p == home or not p.is_relative_to(home):
        return True
    top = p.relative_to(home).parts[0]
    if top in SYSTEM_DIRS or p == TRASH.resolve() or p.is_relative_to(TRASH.resolve()):
        return True
    return top.startswith(".") and top != ".cache"


def to_trash(path: Path, now: float | None = None) -> Path:
    """Move (or, with copy, back up) `path` into a dated trash folder, keeping its home-relative path."""
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(now))
    home = Path.home().resolve()
    rel = path.resolve().relative_to(home) if path.resolve().is_relative_to(home) else Path(path.name)
    dest = TRASH / stamp / rel
    n = 1
    while dest.exists():
        dest = TRASH / f"{stamp}-{n}" / rel
        n += 1
    dest.parent.mkdir(parents=True, exist_ok=True)
    return dest


def _target(args: dict) -> Path:
    raw = args.get("path")
    if not isinstance(raw, str) or not raw.strip():
        raise ToolError("path must be a non-empty string")
    return Path(raw).expanduser()


def _allowed(path: Path, action: str, reason: str, ctx: Context) -> str | None:
    """None if it may go ahead; otherwise the text to return to the model."""
    if not protected(path) and "web" not in ctx.flags:  # after web content, every change needs the owner
        return None
    if ctx.approve is None:
        raise ToolError(f"{path}: needs the owner's approval and no owner is available here")
    status = ctx.approve(f"{action} {path}", reason)
    why = "is protected" if protected(path) else "needs approval after reading web content"
    return None if status == "approved" else f"not done: {path} {why} and the owner's answer was '{status}'."


def delete_path(args: dict, ctx: Context) -> str:
    path, reason = _target(args), str(args.get("reason") or "")
    if not path.exists() and not path.is_symlink():
        raise ToolError(f"no such file or folder: {path}")
    if (msg := _allowed(path, "delete (to trash)", reason, ctx)) is not None:
        return msg
    size = sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) if path.is_dir() else path.lstat().st_size
    dest = to_trash(path)
    shutil.move(str(path), str(dest))
    return (f"moved {path} ({size / 2**20:.1f} MiB) to the trash; it is deleted for good after {TRASH_DAYS} days "
            f"(disk space is freed then, or when the owner says 'empty trash')")


def edit_host_file(args: dict, ctx: Context) -> str:
    path, old, new = _target(args), args.get("old_text"), args.get("new_text")
    if not isinstance(old, str) or not isinstance(new, str) or not old:
        raise ToolError("old_text (non-empty) and new_text must be strings")
    if len(new) > MAX_EDIT_CHARS:
        raise ToolError(f"new_text longer than {MAX_EDIT_CHARS} characters")
    if not path.is_file():
        raise ToolError(f"no such file: {path}")
    text = path.read_text(encoding="utf-8")
    if (n := text.count(old)) != 1:
        raise ToolError(f"old_text must occur exactly once in {path} (found {n} times)")
    if (msg := _allowed(path, "edit", str(args.get("reason") or ""), ctx)) is not None:
        return msg
    shutil.copy2(path, to_trash(path))
    path.write_text(text.replace(old, new), encoding="utf-8")
    return f"edited {path} (original kept in the trash for {TRASH_DAYS} days)"


def empty_trash(older_than_days: float = TRASH_DAYS, now: float | None = None) -> tuple[int, int]:
    """Delete trash folders older than the given age. Returns (folders, bytes freed)."""
    now = time.time() if now is None else now
    n = freed = 0
    if not TRASH.is_dir():
        return 0, 0
    for d in TRASH.iterdir():
        if d.is_dir() and now - d.stat().st_mtime >= older_than_days * 86400:
            freed += sum(f.lstat().st_size for f in d.rglob("*") if f.is_file() or f.is_symlink())
            shutil.rmtree(d)
            n += 1
    return n, freed


HOSTFILE_TOOLS = [
    Tool("delete_path", "Delete a file or folder on this PC by moving it to the trash (kept 7 days, so it can "
         "be restored). Ordinary files in the owner's home need no approval; this system's data and code, "
         "hidden config and anything outside home ask the owner first. Use this instead of rm.",
         {"type": "object", "properties": {"path": {"type": "string"},
                                           "reason": {"type": "string", "description": "one line for the log"}},
          "required": ["path", "reason"]}, delete_path),
    Tool("edit_host_file", "Make a small edit to a text file on this PC: replace old_text (must occur exactly "
         "once) with new_text. The original is kept in the trash for 7 days. Same protection rules as "
         "delete_path. For files in the job workspace use write_file instead.",
         {"type": "object", "properties": {"path": {"type": "string"}, "old_text": {"type": "string"},
                                           "new_text": {"type": "string"}, "reason": {"type": "string"}},
          "required": ["path", "old_text", "new_text", "reason"]}, edit_host_file),
]
