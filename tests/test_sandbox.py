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
def test_errors_and_timeout(tmp_path, monkeypatch):
    import types
    ctx = Context(tmp_path)
    monkeypatch.setattr(sb, "uuid", types.SimpleNamespace(uuid4=lambda: types.SimpleNamespace(hex="pytesttimeout")))
    r = sb.run_code("raise ValueError('bad')", ctx)
    assert r.exit_code == 1 and "ValueError: bad" in r.output
    r = sb.run_code("import time; print('start', flush=True); time.sleep(30)", ctx, timeout_s=3)
    assert r.exit_code is None and "start" in r.output
    names = subprocess.run(["docker", "ps", "--format", "{{.Names}}"], capture_output=True, text=True).stdout
    assert "llm-sbx-pytesttimeo" not in names  # the timed-out container was killed (others may run meanwhile)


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


def test_profiles_set_limits_and_send_temp_files_to_disk(tmp_path):
    chat = " ".join(sb.docker_command(Context(tmp_path), "n"))
    batch = " ".join(sb.docker_command(Context(tmp_path), "n", profile=sb.BATCH))
    assert "--memory 2g --memory-swap 2g --cpus 2" in chat and "--memory 8g --memory-swap 8g --cpus 6" in batch
    assert "TMPDIR=/work/.spill" in chat and sb.BATCH.timeout_s > sb.CHAT.timeout_s


@needs_docker
def test_big_data_tools_spill_to_disk_and_leave_no_temp_files(tmp_path):
    code = ("import duckdb, polars, pyarrow, tempfile, os\n"
            "con = duckdb.connect(); con.execute(\"SET memory_limit='100MB'\")\n"
            "print(con.execute(\"SELECT count(DISTINCT i * 7919 % 5000000) FROM range(20000000) t(i)\").fetchone()[0])\n"
            "print(tempfile.gettempdir())\n")
    r = sb.run_code(code, Context(tmp_path))
    assert r.exit_code == 0 and r.output.split() == ["5000000", "/work/.spill"]
    assert not (tmp_path / ".spill").exists()


@needs_docker
def test_out_of_memory_says_what_to_do_instead(tmp_path):
    r = sb.run_code("x = bytearray(3 * 2**30)", Context(tmp_path))
    assert r.exit_code == 137 and "use duckdb" in r.output


@needs_docker
def test_duckdb_keeps_under_the_container_limit_unless_code_sets_its_own(tmp_path):
    code = ("import duckdb\nq = \"SELECT current_setting('memory_limit')\"\n"
            "print(duckdb.sql(q).fetchall()[0][0], duckdb.connect().execute(q).fetchone()[0],"
            " duckdb.connect(config={'memory_limit': '500MB'}).execute(q).fetchone()[0], sep='|')")
    assert sb.run_code(code, Context(tmp_path)).output.strip() == "1.1 GiB|1.1 GiB|476.8 MiB"  # 60 % of 2g
