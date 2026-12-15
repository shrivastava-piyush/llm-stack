"""Command line for the job queue.

  .venv/bin/python -m agent.cli submit "Compute the CAGR of prices.csv" --file prices.csv
  .venv/bin/python -m agent.cli status 12
  .venv/bin/python -m agent.cli list
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
import time
from contextlib import closing
from pathlib import Path

from agent import jobs
from agent.routing import choose_agent


def submit_job(con: sqlite3.Connection, text: str, agent: str = "auto", tools: bool = False,
               files: tuple[Path, ...] = (), max_tokens: int = 4096,
               workspaces: Path | None = None) -> tuple[int, str, str]:
    """Queue a job; input files imply tools. Returns (job id, agent, routing note)."""
    for f in files:
        if not f.is_file():
            raise ValueError(f"not a file: {f}")
    chosen, note = choose_agent(agent, len(text) + sum(f.stat().st_size for f in files))
    prompt = text
    if files:
        prompt += "\n\nInput files in the workspace: " + ", ".join(f.name for f in files)
    jid = jobs.submit(con, chosen, prompt, max_tokens=max_tokens, tools=tools or bool(files),
                      files=files, workspaces=workspaces)
    return jid, chosen, note


def describe(job: jobs.Job, workspaces: Path | None = None) -> str:
    age = time.time() - job.created
    lines = [f"job {job.id} [{job.agent}{', tools' if job.tools else ''}] {job.status}, "
             f"attempts {job.attempts}, {age / 60:.0f} min old",
             f"prompt: {job.prompt[:200]}"]
    if job.tools:
        lines.append(f"workspace: {jobs.workspace(job.id, workspaces, job.workspace)}")
    if job.result:
        lines += ["", job.result]
    if job.error:
        lines += ["", f"error: {job.error}"]
    return "\n".join(lines)


def list_jobs(con: sqlite3.Connection, n: int = 20) -> str:
    rows = con.execute("SELECT id, agent, status, tools, prompt FROM jobs ORDER BY id DESC LIMIT ?",
                       (n,)).fetchall()
    if not rows:
        return "(no jobs)"
    return "\n".join(f"{i:>5}  {a}  {s:<9}{' T' if t else '  '}  {p[:60].replace(chr(10), ' ')}"
                     for i, a, s, t, p in rows)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Submit and inspect local LLM jobs")
    ap.add_argument("--db", type=Path, default=jobs.DEFAULT_DB)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("submit", help="queue a job")
    s.add_argument("text")
    s.add_argument("--agent", choices=("auto", "gpu", "cpu"), default="auto")
    s.add_argument("--tools", action="store_true", help="run with tools (python sandbox, files)")
    s.add_argument("--file", type=Path, nargs="*", default=[], help="input files (implies --tools)")
    s.add_argument("--max-tokens", type=int, default=4096)
    st = sub.add_parser("status", help="show one job")
    st.add_argument("id", type=int)
    ls = sub.add_parser("list", help="recent jobs")
    ls.add_argument("-n", type=int, default=20)
    a = ap.parse_args(argv)

    a.db.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(a.db)) as con:
        jobs.init(con)
        if a.cmd == "submit":
            try:
                jid, agent, note = submit_job(con, a.text, a.agent, a.tools, tuple(a.file), a.max_tokens)
            except (ValueError, OSError) as e:
                sys.exit(f"error: {e}")
            print(f"job {jid} queued on the {agent} agent" + (f" ({note})" if note else ""))
        elif a.cmd == "status":
            job = jobs.get(con, a.id)
            if job is None:
                sys.exit(f"no job {a.id}")
            print(describe(job))
        else:
            print(list_jobs(con, a.n))


if __name__ == "__main__":
    main()
