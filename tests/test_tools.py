import pytest

from tools.base import Context, Registry, Tool, ToolError
from tools.files import FILE_TOOLS, MAX_LIST, MAX_READ_CHARS


@pytest.fixture
def ctx(tmp_path):
    ws = tmp_path / "job"
    ws.mkdir()
    return Context(ws)


@pytest.fixture
def reg():
    return Registry(FILE_TOOLS)


def test_registry_schemas_and_duplicates(reg):
    assert reg.names() == ["read_file", "write_file", "list_files"]
    s = reg.schemas()[1]
    assert s["type"] == "function" and s["function"]["name"] == "write_file"
    assert s["function"]["parameters"]["required"] == ["path", "content"]
    with pytest.raises(ValueError):
        Registry(FILE_TOOLS + FILE_TOOLS[:1])


def test_registry_call_never_raises(reg, ctx):
    assert reg.call("nope", {}, ctx) == "error: unknown tool 'nope' (available: list_files, read_file, write_file)"
    assert reg.call("read_file", None, ctx) == "error: arguments are not a JSON object"
    assert reg.call("write_file", {"path": "a"}, ctx) == "error: missing argument 'content'"
    boom = Tool("boom", "", {"type": "object"}, lambda a, c: 1 / 0)
    assert Registry([boom]).call("boom", {}, ctx) == "error: ZeroDivisionError: division by zero"


def test_write_read_list_roundtrip(reg, ctx):
    assert reg.call("write_file", {"path": "out/r.txt", "content": "héllo"}, ctx) == "wrote 5 chars to out/r.txt"
    assert reg.call("read_file", {"path": "out/r.txt"}, ctx) == "héllo"
    (ctx.workspace / "a.csv").write_text("x,y\n")
    assert reg.call("list_files", {}, ctx) == "a.csv  (4 bytes)\nout/r.txt  (6 bytes)"
    assert reg.call("list_files", {"path": "out"}, ctx) == "out/r.txt  (6 bytes)"


@pytest.mark.parametrize("path", ["/etc/passwd", "../outside.txt", "out/../../x", ""])
def test_paths_outside_workspace_are_refused(reg, ctx, path):
    assert reg.call("read_file", {"path": path}, ctx).startswith("error: ")
    assert reg.call("write_file", {"path": path, "content": "x"}, ctx).startswith("error: ")
    assert not (ctx.workspace.parent / "outside.txt").exists()


def test_symlink_out_of_workspace_is_refused_and_not_listed(reg, ctx, tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("key")
    (ctx.workspace / "link").symlink_to(secret)
    assert reg.call("read_file", {"path": "link"}, ctx) == "error: path escapes workspace"
    assert reg.call("write_file", {"path": "link", "content": "x"}, ctx) == "error: path escapes workspace"
    assert secret.read_text() == "key"
    assert reg.call("list_files", {}, ctx) == "(no files)"


def test_read_limits_and_errors(reg, ctx):
    (ctx.workspace / "big.txt").write_text("a" * (MAX_READ_CHARS + 10))
    out = reg.call("read_file", {"path": "big.txt"}, ctx)
    assert out.endswith(f"[truncated: {MAX_READ_CHARS + 10} chars total]")
    assert reg.call("read_file", {"path": "missing"}, ctx) == "error: no such file: missing"
    assert reg.call("read_file", {"path": "."}, ctx) == "error: path is a directory"
    assert reg.call("write_file", {"path": "a", "content": 5}, ctx) == "error: content must be a string"


def test_list_caps_output(reg, ctx):
    for i in range(MAX_LIST + 3):
        (ctx.workspace / f"f{i:04d}").write_text("")
    lines = reg.call("list_files", {}, ctx).splitlines()
    assert len(lines) == MAX_LIST + 1 and lines[-1] == "[... 3 more]"


def test_tool_error_message_passes_through(ctx):
    def fail(a, c):
        raise ToolError("bad input")
    assert Registry([Tool("t", "", {"type": "object"}, fail)]).call("t", {}, ctx) == "error: bad input"
