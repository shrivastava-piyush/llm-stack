import pytest

import tools.hostfiles as hf
from tools.base import Context, Registry


@pytest.fixture
def home(tmp_path, monkeypatch):
    h = tmp_path / "home"
    h.mkdir()
    monkeypatch.setattr(hf.Path, "home", lambda: h)
    monkeypatch.setattr(hf, "TRASH", h / ".local/share/llm-trash")
    return h


def test_protection_rules(home):
    for p in ("Downloads/a.zip", "notes.txt", "workspace/x/y.py", ".cache/pip/z"):
        assert not hf.protected(home / p), p
    for p in ("llm-data/jobs.db", "llm-stack/README.md", ".ssh/id_ed25519", ".bashrc", ".config/x", ".claude/s"):
        assert hf.protected(home / p), p
    assert hf.protected(home) and hf.protected(home.parent / "etc")
    assert hf.protected(hf.TRASH / "x")


def test_delete_moves_to_trash_without_asking(home):
    f = home / "Downloads" / "big.iso"
    f.parent.mkdir()
    f.write_bytes(b"x" * 2048)
    ctx = Context(home, approve=lambda c, r: pytest.fail("must not ask"))
    out = Registry(hf.HOSTFILE_TOOLS).call("delete_path", {"path": str(f), "reason": "space"}, ctx)
    assert out.startswith(f"moved {f} (0.0 MiB) to the trash") and not f.exists()
    trashed = list(hf.TRASH.rglob("big.iso"))
    assert len(trashed) == 1 and trashed[0].read_bytes() == b"x" * 2048
    assert trashed[0].relative_to(hf.TRASH).parts[1:] == ("Downloads", "big.iso")


def test_protected_paths_ask(home):
    secret = home / ".ssh" / "id"
    secret.parent.mkdir()
    secret.write_text("k")
    asked = []
    ctx = Context(home, approve=lambda c, r: asked.append(c) or "denied")
    out = Registry(hf.HOSTFILE_TOOLS).call("delete_path", {"path": str(secret), "reason": "r"}, ctx)
    assert out.startswith("not done") and secret.exists() and asked == [f"delete (to trash) {secret}"]


def test_edit_keeps_original(home):
    f = home / "todo.md"
    f.write_text("- buy milk\n- call bob\n")
    ctx = Context(home)
    reg = Registry(hf.HOSTFILE_TOOLS)
    args = {"path": str(f), "old_text": "call bob", "new_text": "call alice", "reason": "fix"}
    assert reg.call("edit_host_file", args, ctx).startswith(f"edited {f}")
    assert f.read_text() == "- buy milk\n- call alice\n"
    assert next(hf.TRASH.rglob("todo.md")).read_text() == "- buy milk\n- call bob\n"
    assert "exactly once" in reg.call("edit_host_file", {**args, "old_text": "- "}, ctx)


def test_empty_trash_by_age(home):
    old, new = hf.TRASH / "20250101-000000", hf.TRASH / "20251214-000000"
    for d in (old, new):
        d.mkdir(parents=True)
        (d / "f").write_bytes(b"12345")
    import os
    os.utime(old, (0, 0))
    assert hf.empty_trash(older_than_days=7) == (1, 5)
    assert not old.exists() and new.exists()
