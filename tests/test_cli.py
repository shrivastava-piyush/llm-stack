import sqlite3

import pytest

from agent import jobs
from agent.cli import describe, list_jobs, main, submit_job
from agent.routing import CPU_MAX_INPUT_TOKENS, choose_agent, estimate_tokens


def test_routing():
    assert estimate_tokens(9) == 3
    assert choose_agent("auto", 10) == ("gpu", "")
    assert choose_agent("cpu", 4 * CPU_MAX_INPUT_TOKENS) == ("cpu", "")
    agent, note = choose_agent("cpu", 4 * CPU_MAX_INPUT_TOKENS + 1)
    assert agent == "gpu" and "too long for the CPU agent" in note
    with pytest.raises(ValueError):
        choose_agent("tpu", 1)


@pytest.fixture
def con(tmp_path):
    c = sqlite3.connect(tmp_path / "jobs.db")
    jobs.init(c)
    return c


def test_submit_with_files_implies_tools(con, tmp_path):
    f = tmp_path / "prices.csv"
    f.write_text("date,close\n")
    jid, agent, note = submit_job(con, "CAGR?", "cpu", files=(f,), workspaces=tmp_path / "ws")
    job = jobs.get(con, jid)
    assert (agent, note, job.agent, job.tools) == ("cpu", "", "cpu", True)
    assert job.prompt == "CAGR?\n\nInput files in the workspace: prices.csv"
    assert (tmp_path / "ws" / str(jid) / "prices.csv").exists()
    with pytest.raises(ValueError, match="not a file"):
        submit_job(con, "x", files=(tmp_path / "nope.csv",))


def test_long_cpu_input_goes_to_gpu(con, tmp_path):
    f = tmp_path / "log.txt"
    f.write_text("x" * (4 * CPU_MAX_INPUT_TOKENS + 100))
    _, agent, note = submit_job(con, "count errors", "cpu", files=(f,), workspaces=tmp_path / "ws")
    assert agent == "gpu" and note


def test_describe_and_list(con):
    assert list_jobs(con) == "(no jobs)"
    jid = jobs.submit(con, "gpu", "line one\nline two", tools=True)
    jobs.finish(con, jid, "42")
    out = describe(jobs.get(con, jid))
    assert out.startswith(f"job {jid} [gpu, tools] done") and out.endswith("\n\n42")
    assert list_jobs(con) == f"{jid:>5}  gpu  done      T  line one line two"


def test_main_submit_status_list(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(jobs, "WORKSPACES", tmp_path / "ws")
    db = ["--db", str(tmp_path / "j.db")]
    main(db + ["submit", "hello", "--agent", "cpu"])
    assert capsys.readouterr().out == "job 1 queued on the cpu agent\n"
    main(db + ["status", "1"])
    assert "job 1 [cpu] queued" in capsys.readouterr().out
    main(db + ["list"])
    assert "hello" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="no job 9"):
        main(db + ["status", "9"])
