import shutil
import subprocess

import pytest

import tools.sandbox as sb
from tools.base import Context, Registry


def image_present() -> bool:
    if shutil.which("docker") is None:
        return False
    return subprocess.run(["docker", "image", "inspect", sb.IMAGE], capture_output=True).returncode == 0


needs_docker = pytest.mark.skipif(not image_present(), reason="docker or sandbox image missing")


def test_command_is_locked_down(tmp_path):
    cmd = sb.docker_command(Context(tmp_path), "n1")
    joined = " ".join(cmd)
    for flag in ("--network none", "--read-only", "--cap-drop ALL", "no-new-privileges", "--pids-limit 256",
                 f"-v {tmp_path.resolve()}:/work"):
        assert flag in joined
    assert cmd[-2:] == ["python", "-"]


def test_clip_keeps_head_and_tail():
    out = sb.clip("a" * 10 + "b" * 10, limit=8)
    assert out == "aaaa\n[... 12 chars cut ...]\nbbbb"
    assert sb.clip("short", 8) == "short"


def test_empty_code_is_refused(tmp_path):
    assert Registry([sb.PYTHON_TOOL]).call("python", {"code": " "}, Context(tmp_path)) == \
        "error: code must be a non-empty string"


@needs_docker
def test_runs_code_in_workspace_without_network(tmp_path):
    (tmp_path / "in.csv").write_text("x\n1\n2\n4\n")
    reg = Registry([sb.PYTHON_TOOL])
    code = ("import pandas as pd, socket\n"
            "print(pd.read_csv('in.csv').x.sum())\n"
            "open('out.txt', 'w').write('done')\n"
            "try:\n    socket.create_connection(('1.1.1.1', 53), timeout=2); print('net')\n"
            "except OSError:\n    print('no net')\n")
    assert reg.call("python", {"code": code}, Context(tmp_path)) == "exit 0\n7\nno net\n"
    assert (tmp_path / "out.txt").read_text() == "done"


@needs_docker
def test_errors_and_timeout(tmp_path):
    ctx = Context(tmp_path)
    r = sb.run_code("raise ValueError('bad')", ctx)
    assert r.exit_code == 1 and "ValueError: bad" in r.output
    r = sb.run_code("import time; print('start', flush=True); time.sleep(30)", ctx, timeout_s=3)
    assert r.exit_code is None and "start" in r.output
    names = subprocess.run(["docker", "ps", "--format", "{{.Names}}"], capture_output=True, text=True).stdout
    assert "llm-sbx-" not in names  # the timed-out container was killed


@pytest.mark.parametrize("code", ["import numpy as np\nx = np.random.normal(0, 1, 100)",
                                  "import random\nprint(random.random())",
                                  "rng = np.random.default_rng(1)",
                                  "# Create realistic backtest data based on known patterns\nd = [1, 2]",
                                  "data = [3.4, -4.1]  # hypothetical earnings moves"])
def test_random_or_invented_data_is_refused(code, tmp_path):
    from tools.sandbox import python_tool
    from tools.base import Context
    assert python_tool({"code": code}, Context(tmp_path)).startswith("refused:")


def test_real_analysis_code_is_not_refused():
    from tools.sandbox import refusal
    assert refusal("import pandas as pd\ndf = pd.read_csv('data/CCL_daily.csv')  # real prices\nprint(df.close.pct_change().std())") is None
