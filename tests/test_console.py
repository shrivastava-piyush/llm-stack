"""The self-healing console (scripts/console-session.sh) on a throwaway tmux server with a fake claude."""
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

import pytest

REPO = Path(__file__).parent.parent
SCRIPT = REPO / "scripts/console-session.sh"
pytestmark = pytest.mark.skipif(shutil.which("tmux") is None, reason="needs tmux")


def wait(check, timeout=10.0):
    end = time.time() + timeout
    while time.time() < end:
        if got := check():
            return got
        time.sleep(0.05)
    raise AssertionError("timed out")


@pytest.fixture
def console(tmp_path):
    """Starts tmux as the service does (-D), without systemd. `mode` file: ok | broken (--continue fails)."""
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (tmp_path / "ps").write_text("")  # what the fake ps prints: other terminals' processes
    (tmp_path / "mode").write_text("ok")
    (bin_ / "ps").write_text(f"#!/bin/sh\ncat {tmp_path}/ps\n")
    (bin_ / "fake-claude").write_text(
        f'#!/bin/bash\necho "$$ $*" >> {tmp_path}/starts\n'
        f'[[ $(cat {tmp_path}/mode) = broken && "$*" = *--continue* ]] && exit 1\nexec cat\n')
    for f in bin_.iterdir():
        f.chmod(0o755)
    (tmp_path / "env").write_text('CONSOLE_CLAUDE_ARGS="--flag-from-env"\n')
    sock = f"pytest-{os.getpid()}-{tmp_path.name}"[:60]
    env = {k: v for k, v in os.environ.items() if k != "TMUX"} | {
        "PATH": f"{bin_}:{os.environ['PATH']}", "CONSOLE_SOCKET": sock, "CONSOLE_DIR": str(tmp_path),
        "CONSOLE_ENV": str(tmp_path / "env"), "CONSOLE_CLAUDE": str(bin_ / "fake-claude"), "CONSOLE_RETRY_S": "0.1"}

    class Console:
        dir = tmp_path

        def tmux(self, *a):
            return subprocess.run(["tmux", "-L", sock, *a], env=env, capture_output=True, text=True)

        def start(self):
            self.server = subprocess.Popen(["tmux", "-L", sock, "-D", "-f", "/dev/null"], env=env,
                                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run([SCRIPT, "create"], env=env, check=True, timeout=10)

        def starts(self):
            f = tmp_path / "starts"
            return [line.split(" ", 1) for line in f.read_text().splitlines()] if f.exists() else []

    c = Console()
    yield c
    c.tmux("kill-server")
    c.server.wait(timeout=5)


def test_claude_is_restarted_after_exit_keys_and_after_a_crash(console):
    console.start()
    wait(lambda: len(console.starts()) == 1)
    assert console.starts()[0][1] == "--flag-from-env --continue"
    for _ in range(6):  # what closed the old session: end-of-input keys
        console.tmux("send-keys", "-t", "main", "C-d")
        time.sleep(0.05)
    wait(lambda: len(console.starts()) >= 2)
    assert console.server.poll() is None  # tmux and the window survived
    time.sleep(1)  # let the restarts from the key burst settle, so the last pid is the running one
    n = len(console.starts())
    os.kill(int(console.starts()[-1][0]), signal.SIGKILL)
    wait(lambda: len(console.starts()) > n)


def test_ctrl_c_does_not_end_the_window(console):
    console.start()
    wait(lambda: len(console.starts()) == 1)
    for _ in range(5):
        console.tmux("send-keys", "-t", "main", "C-c")
        time.sleep(0.05)
    wait(lambda: len(console.starts()) >= 2)
    assert console.tmux("has-session", "-t", "main").returncode == 0


def test_unopenable_conversation_falls_back_to_a_new_one(console):
    (console.dir / "mode").write_text("broken")
    console.start()
    wait(lambda: console.starts() and console.starts()[-1][1] == "--flag-from-env")
    assert [a for _, a in console.starts()[:3]] == ["--flag-from-env --continue"] * 3


def test_standby_while_claude_is_open_elsewhere_then_takes_over(console):
    (console.dir / "ps").write_text("pts/3 claude\n? claude\n")
    console.start()
    time.sleep(0.6)
    assert console.starts() == []
    (console.dir / "ps").write_text("? claude\n")  # only a background worker call is left
    wait(lambda: len(console.starts()) == 1)


def test_server_exits_when_its_session_is_closed_so_systemd_rebuilds_it(console):
    console.start()
    console.tmux("kill-session", "-t", "main")
    assert console.server.wait(timeout=5) is not None


def test_quick_clean_closes_never_drop_the_conversation(console):
    console.start()
    for i in range(1, 5):  # more than the 3 failed starts that trigger a new conversation
        wait(lambda: len(console.starts()) >= i)
        time.sleep(0.2)
        console.tmux("send-keys", "-t", "main", "C-d")
    wait(lambda: len(console.starts()) >= 5)
    assert all(a.endswith("--continue") for _, a in console.starts())


def test_service_always_restarts_and_never_gives_up():
    unit = (REPO / "deploy/systemd-user/llm-console.service").read_text()
    assert "Restart=always" in unit and "StartLimitIntervalSec=0" in unit and "OOMPolicy=continue" in unit
