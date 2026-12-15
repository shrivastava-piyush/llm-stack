"""End-to-end check of the approval rules with the real GPU model and worker code, without the owner.

Uses a temporary jobs database (the chat bot only watches the live one, so nothing reaches the phone) and a
scripted "owner" thread that answers approval requests. Scratch files live in ~/llm-e2e-scratch and are
removed afterwards, with their trash copies.
Run: .venv/bin/python -m trials.e2e_approvals
"""
from __future__ import annotations

import shutil
import sqlite3
import sys
import tempfile
import threading
import time
from contextlib import closing
from pathlib import Path

from agent import approvals, jobs
from agent.backends import default_backends
from agent.worker import run_once
from tools import hostfiles

SCRATCH = Path.home() / "llm-e2e-scratch"


def owner(db: Path, answers: list[str], seen: list[str], stop: threading.Event) -> None:
    """Answers pending requests in order with the scripted replies ('yes', 'no', 'yes all')."""
    with closing(sqlite3.connect(db)) as con:
        while not stop.is_set():
            for a in approvals.pending_unannounced(con):
                approvals.mark_announced(con, a.id)
                seen.append(a.command)
                reply = answers.pop(0) if answers else "no"
                approvals.decide_oldest(con, reply != "no", rest_of_job=reply == "yes all")
            stop.wait(0.5)


def run(prompt: str, answers: list[str], tmp: Path) -> tuple[jobs.Job, list[str], list[tuple]]:
    tmp.mkdir(parents=True)
    db = tmp / "jobs.db"
    with closing(sqlite3.connect(db)) as con:
        jobs.init(con)
        approvals.init(con)
        jid = jobs.submit(con, "gpu", prompt, tools=True)
        seen: list[str] = []
        stop = threading.Event()
        t = threading.Thread(target=owner, args=(db, answers, seen, stop), daemon=True)
        t.start()
        run_once(con, default_backends()["gpu"], None, workspaces=tmp / "ws")
        stop.set()
        t.join()
        rows = con.execute("SELECT status, command FROM approvals WHERE job_id = ? ORDER BY id", (jid,)).fetchall()
        return jobs.get(con, jid), seen, rows


def main() -> None:
    if default_backends()["gpu"].health() != "ok":
        sys.exit("GPU model is not up")
    SCRATCH.mkdir(exist_ok=True)
    (SCRATCH / "a.log").write_text("x\n")
    (SCRATCH / "junk.tmp").write_bytes(b"0" * 1000)
    results = []
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        job, asked, rows = run(f"Use run_command to run: find {SCRATCH} -name '*.log'   and tell me what it found.",
                               [], tmp / "1")
        results.append(("find runs without asking", not asked and any(s == "auto" for s, _ in rows)
                        and "a.log" in (job.result or ""), f"asked={asked} rows={rows}"))
        job, asked, rows = run(f"Delete the file {SCRATCH / 'junk.tmp'}; it is not needed.", [], tmp / "2")
        trashed = list(hostfiles.TRASH.rglob("llm-e2e-scratch/junk.tmp"))
        results.append(("delete goes to trash without asking",
                        not asked and not (SCRATCH / "junk.tmp").exists() and bool(trashed), f"asked={asked}"))
        job, asked, rows = run("Use run_command to run these two commands one after the other: "
                               "`kill -0 999998` and then `kill -0 999997` (both PIDs do not exist; report the "
                               "errors).", ["yes all"], tmp / "3")
        results.append(("risky asks once, 'yes all' covers the rest",
                        len(asked) == 1 and [s for s, _ in rows].count("approved") >= 2, f"asked={asked} rows={rows}"))
    for t in hostfiles.TRASH.glob("*/llm-e2e-scratch"):
        shutil.rmtree(t.parent)
    shutil.rmtree(SCRATCH)
    for name, ok, detail in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}" + ("" if ok else f"   ({detail})"))
    sys.exit(0 if all(ok for _, ok, _ in results) else 1)


if __name__ == "__main__":
    main()
