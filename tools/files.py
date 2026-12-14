"""File tools confined to the job workspace (no absolute paths, no escape via .. or symlinks).

Drafted by the local Qwen3.5-35B from a spec, reviewed and fixed by Claude.
"""
from __future__ import annotations

from pathlib import Path

from tools.base import Context, Tool, ToolError

MAX_READ_CHARS = 50_000
MAX_WRITE_CHARS = 1_000_000
MAX_LIST = 500


def resolve(ctx: Context, path: str) -> Path:
    """Absolute, symlink-free path inside the workspace, or ToolError."""
    if not isinstance(path, str) or not path:
        raise ToolError("empty path")
    p = Path(path)
    if p.is_absolute():
        raise ToolError("absolute path not allowed")
    target = (ctx.workspace / p).resolve()
    workspace_resolved = ctx.workspace.resolve()
    if not target.is_relative_to(workspace_resolved):
        raise ToolError("path escapes workspace")
    return target


def read_file(args: dict, ctx: Context) -> str:
    path = args.get("path")
    if not path:
        raise ToolError("missing path")
    target = resolve(ctx, path)
    if not target.exists():
        raise ToolError(f"no such file: {path}")
    if target.is_dir():
        raise ToolError("path is a directory")
    content = target.read_text(encoding="utf-8", errors="replace")
    if len(content) > MAX_READ_CHARS:
        return content[:MAX_READ_CHARS] + f"\n[truncated: {len(content)} chars total]"
    return content


def write_file(args: dict, ctx: Context) -> str:
    path = args.get("path")
    content = args.get("content")
    if not path:
        raise ToolError("missing path")
    if not isinstance(content, str):
        raise ToolError("content must be a string")
    if len(content) > MAX_WRITE_CHARS:
        raise ToolError("content exceeds max write size")
    target = resolve(ctx, path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"wrote {len(content)} chars to {path}"


def list_files(args: dict, ctx: Context) -> str:
    path = args.get("path", ".")
    target = resolve(ctx, path)
    if not target.exists():
        raise ToolError(f"no such directory: {path}")
    if not target.is_dir():
        raise ToolError("path is not a directory")
    root = ctx.workspace.resolve()
    found = [p for p in sorted(target.rglob("*")) if p.is_file() and not p.is_symlink()]
    if not found:
        return "(no files)"
    lines = [f"{p.relative_to(root)}  ({p.stat().st_size} bytes)" for p in found[:MAX_LIST]]
    if len(found) > MAX_LIST:
        lines.append(f"[... {len(found) - MAX_LIST} more]")
    return "\n".join(lines)


FILE_TOOLS: list[Tool] = [
    Tool(
        name="read_file",
        description="Read the contents of a file in the workspace.",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to the file relative to workspace"}
            },
            "required": ["path"]
        },
        run=read_file
    ),
    Tool(
        name="write_file",
        description="Write content to a file in the workspace.",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to the file relative to workspace"},
                "content": {"type": "string", "description": "Content to write"}
            },
            "required": ["path", "content"]
        },
        run=write_file
    ),
    Tool(
        name="list_files",
        description="List files in a directory recursively.",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Directory path relative to workspace (default: .)"}
            },
            "required": []
        },
        run=list_files
    )
]
