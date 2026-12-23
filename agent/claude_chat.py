"""Full Claude Code sessions for chats in "claude" mode: the same abilities as in a terminal on this PC.

A chat message is a job with agent "claude" (agent/jobs.py); this service runs them, one long-lived
`claude -p` process per chat (stream-json in and out), so as in the terminal:
- the conversation continues across messages, days and restarts (each chat keeps its own session id);
- a message sent while Claude works reaches it mid-task; `stop` (jobs cancelled) interrupts it;
- background work Claude starts keeps running and it reports back on its own when that ends.
Progress, extra messages and files for the chat go through tables the bot polls (chat/bot.py), so nothing is
lost when either service restarts; a message cut off by a restart runs again with a note saying so.

Claude's flags (permission mode, model) are the owner's: CLAUDE_CHAT_ARGS in ~/llm-data/claude-chat.env.
Run: .venv/bin/python -m agent.claude_chat   (service: deploy/systemd-user/llm-claude-worker.service)
"""
from __future__ import annotations

import json
import logging
import os
import queue
import shlex
import signal
import sqlite3
import subprocess
import threading
import time
import uuid
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass, field, replace
from pathlib import Path

from agent import audit, jobs, usage_guard
from agent.claude_cli import Limits, Refusal, claude_bin, parse_limits, parse_refusal, parse_result

AGENT = "claude"
POLL_S = 1.0
IDLE_S = 900.0            # an idle session is closed after this (the next message reopens it from disk)
BACKGROUND_MAX_S = 12 * 3600.0  # ... unless background work is still running, up to this long
STOP_GRACE_S = 15.0       # after an interrupt, before the process is killed
CLOSE_S = 4.0
MAX_STEPS_SHOWN = 4
MAX_RUNS = 3              # runs of one message that restarts keep cutting off
LOCAL_TAKES_OVER = {"frontier_llm"}  # blocks after which the GPU model gets the message (owner, 2026-12-21)
BLOCKED = "Claude blocked"  # route_reason of those jobs: chat/commands.py labels their answers
CWD = Path(os.environ.get("CLAUDE_CHAT_DIR", Path.home()))  # like the terminal: same memory and settings
ARGS = os.environ.get("CLAUDE_CHAT_ARGS", "--permission-mode auto")
log = logging.getLogger("agent.claude_chat")

SCHEMA = """
CREATE TABLE IF NOT EXISTS claude_sessions (
    room_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    started INTEGER NOT NULL DEFAULT 0,   -- 1: exists on disk, continue it
    fork_from TEXT,                       -- start as a copy of this conversation
    model TEXT                            -- the owner's choice for this chat, else Claude Code's default
);
CREATE TABLE IF NOT EXISTS claude_progress (
    job_id INTEGER PRIMARY KEY,
    started REAL NOT NULL,
    steps INTEGER NOT NULL DEFAULT 0,
    recent TEXT NOT NULL DEFAULT '[]',    -- JSON: the last things Claude did or said
    event_id TEXT,                        -- the bot's live message in the chat, edited as work goes on
    shown TEXT                            -- what that message says now
);
CREATE TABLE IF NOT EXISTS claude_outgoing (
    id INTEGER PRIMARY KEY,
    room_id TEXT NOT NULL,
    kind TEXT NOT NULL,                   -- text | file
    body TEXT NOT NULL,                   -- the message, or the file's path
    sent INTEGER NOT NULL DEFAULT 0
);
"""
SYSTEM = (
    "You are talking with the owner through a chat app on their phone (Element), not a terminal. You have the same "
    "tools and permissions as in a terminal session on this PC. Differences: the owner sees only your final reply "
    "of each turn plus a short live list of your steps, so put everything they need in the final reply. If more "
    "messages arrive while you work, the final reply must answer every one of them, the first included. Write for "
    "a phone (answer first, short, Markdown, no wide tables). There are no dialogs: if you need a decision, ask it "
    "in your reply and end the turn, but ask rarely and pick sensible defaults. The owner often dictates, so read "
    "odd words by sound. They may be away from the PC and cannot type in its terminal. To send a file or picture "
    "to the chat, copy it into {outbox} (it is sent when your turn ends). Background commands work: you are "
    "called again when they finish. You run inside llm-claude-worker.service: restarting that service cuts off "
    "your own turn, so do it last; you are then started again with a note. Never use the owner's chat account for "
    "tests."
)
CUT_OFF = ("[Automatic note: the service restarted while you were working on the message below, so this is its "
           "second run. Check what is already done before repeating anything.]\n\n")


def init(con: sqlite3.Connection) -> None:
    con.executescript(SCHEMA)
    con.commit()


@dataclass
class Session:
    session_id: str
    started: bool
    fork_from: str | None
    model: str | None


def session(con: sqlite3.Connection, room_id: str) -> Session:
    """The chat's session, created on first use."""
    con.execute("INSERT OR IGNORE INTO claude_sessions (room_id, session_id) VALUES (?, ?)",
                (room_id, str(uuid.uuid4())))
    con.commit()
    sid, started, fork, model = con.execute("SELECT session_id, started, fork_from, model FROM claude_sessions"
                                            " WHERE room_id = ?", (room_id,)).fetchone()
    return Session(sid, bool(started), fork, model)


def new_session(con: sqlite3.Connection, room_id: str, fork_from: str | None = None) -> None:
    """The chat's next message starts a fresh conversation (or a copy of `fork_from`)."""
    session(con, room_id)
    con.execute("UPDATE claude_sessions SET session_id = ?, started = 0, fork_from = ? WHERE room_id = ?",
                (str(uuid.uuid4()), fork_from, room_id))
    con.commit()


def set_model(con: sqlite3.Connection, room_id: str, model: str | None) -> None:
    session(con, room_id)
    con.execute("UPDATE claude_sessions SET model = ? WHERE room_id = ?", (model, room_id))
    con.commit()


def command(s: Session, outbox: Path, args: str = ARGS) -> list[str]:
    cmd = [claude_bin(), "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
           "--replay-user-messages", "--disallowedTools", "AskUserQuestion,EnterPlanMode,ExitPlanMode",
           "--append-system-prompt", SYSTEM.format(outbox=outbox), *shlex.split(args)]
    if s.model:
        cmd += ["--model", s.model]
    if s.started:
        return cmd + ["--resume", s.session_id]
    if s.fork_from:
        return cmd + ["--resume", s.fork_from, "--fork-session", "--session-id", s.session_id]
    return cmd + ["--session-id", s.session_id]


def describe(block: dict) -> str:
    """One short line for a tool call: what Claude is doing, for the progress message."""
    name, i = str(block.get("name") or "tool"), block.get("input") or {}
    if name == "Bash":
        text = "⚙️ " + str(i.get("description") or i.get("command") or "command")
    elif name in ("Read", "Edit", "Write", "NotebookEdit"):
        verb = {"Read": "📖 Reading", "Write": "📝 Writing"}.get(name, "✏️ Editing")
        text = f"{verb} {Path(str(i.get('file_path') or i.get('notebook_path') or '?')).name}"
    elif name in ("WebSearch", "WebFetch"):
        text = f"🌐 {i.get('query') or i.get('url') or 'web'}"
    elif name in ("Agent", "Task"):
        text = f"🤖 Helper: {i.get('description') or 'task'}"
    else:
        text = f"🔧 {name.removeprefix('mcp__').replace('__', ': ')}"
    return " ".join(text.split())[:120]


@dataclass
class Active:
    """A message given to the running process."""
    job: jobs.Job
    seen: bool = False     # Claude has read it (a result after this answers it)
    steps: list[str] = field(default_factory=list)
    count: int = 0


class Room:
    """One chat's Claude process, run in its own thread."""

    def __init__(self, room_id: str, outbox: Path, db: Path, audit_db: Path,
                 spawn: Callable[[list[str]], subprocess.Popen] | None = None):
        self.room_id, self.outbox, self.db, self.audit_db = room_id, outbox, db, audit_db
        self.spawn = spawn or self._spawn
        self.proc: subprocess.Popen | None = None
        self.active: dict[str, Active] = {}
        self.background = False
        self.interrupted: float | None = None
        self.refusal: Refusal | None = None  # in the current turn
        self.cost = 0.0
        self.limits: Limits | None = None
        self.errors: list[str] = []
        self.events: queue.Queue = queue.Queue()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, name=f"claude-{room_id[:8]}", daemon=True)

    @staticmethod
    def _spawn(cmd: list[str]) -> subprocess.Popen:
        env = {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDECODE", "CLAUDE_CODE_SESSION"))}
        return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, cwd=CWD, env=env, start_new_session=True)

    # --- process input ---------------------------------------------------------------------------------

    def _write(self, message: dict) -> None:
        self.proc.stdin.write(json.dumps(message) + "\n")
        self.proc.stdin.flush()

    def _send(self, job: jobs.Job) -> None:
        key = str(uuid.uuid4())
        self.active[key] = Active(job)
        self.con.execute("INSERT INTO claude_progress (job_id, started) VALUES (?, ?) ON CONFLICT(job_id)"
                         " DO UPDATE SET started = excluded.started, steps = 0",  # second run: same live message
                         (job.id, time.time()))
        self.con.commit()
        text = (CUT_OFF if job.attempts > 1 else "") + job.prompt
        self._write({"type": "user", "uuid": key, "message": {"role": "user", "content": text}})

    def _take_new(self) -> bool:
        """Claim the chat's waiting messages and hand them over, also while Claude is working."""
        took = False
        while (job := claim(self.con, self.room_id)) is not None:
            if why := self._blocked():
                jobs.fail(self.con, job.id, f"Claude is not available now: {why}")
            elif job.attempts > MAX_RUNS:
                jobs.fail(self.con, job.id, "restarts kept cutting this off; please send it again")
            else:
                self._send(job)
                took = True
        return took

    def _blocked(self) -> str:
        with closing(audit.connect(self.audit_db)) as acon:
            usage_guard.init(acon)
            return usage_guard.allowed(acon, owner_asked=True)[1]

    def _check_cancelled(self) -> None:
        """`stop` in the chat cancels its jobs: interrupt Claude if one of them is being worked on."""
        gone = [k for k, a in self.active.items() if jobs.get(self.con, a.job.id).status == "cancelled"]
        if gone and self.interrupted is None:
            self.interrupted = time.time()
            self._write({"type": "control_request", "request_id": str(uuid.uuid4()),
                         "request": {"subtype": "interrupt"}})
        elif self.interrupted and time.time() - self.interrupted > STOP_GRACE_S:
            log.warning("interrupt ignored in %s: killing", self.room_id)
            self._kill()

    # --- process output --------------------------------------------------------------------------------

    def _on_event(self, e: dict) -> None:
        kind = e.get("type")
        if refusal := parse_refusal(e):
            log.warning("%s: %s", self.room_id, refusal)
            self.refusal = refusal
        elif kind == "system" and e.get("subtype") == "init" and not self.session.started:
            self.session.started, self.session.fork_from = True, None
            self.con.execute("UPDATE claude_sessions SET started = 1, fork_from = NULL WHERE room_id = ? AND"
                             " session_id = ?", (self.room_id, self.session.session_id))
            self.con.commit()
        elif kind == "system" and e.get("subtype") == "background_tasks_changed":
            self.background = bool(e.get("tasks"))
        elif kind == "user" and e.get("isReplay") and e.get("uuid") in self.active:
            self.active[e["uuid"]].seen = True
        elif kind == "rate_limit_event":
            self.limits = parse_limits(e) or self.limits
        elif kind == "assistant" and not e.get("parent_tool_use_id"):
            for block in (e.get("message") or {}).get("content") or []:
                if block.get("type") == "tool_use":
                    self._step(describe(block), tool=True)
                elif block.get("type") == "text" and block.get("text", "").strip():
                    self._step("💬 " + " ".join(block["text"].split())[:200])
        elif kind == "result":
            self._on_result(e)

    def _step(self, line: str, tool: bool = False) -> None:
        for a in list(self.active.values())[:1]:  # messages that joined later share the first one's live message
            a.count += tool
            a.steps = (a.steps + [line])[-MAX_STEPS_SHOWN:]
            self.con.execute("UPDATE claude_progress SET steps = ?, recent = ? WHERE job_id = ?",
                             (a.count, json.dumps(a.steps), a.job.id))
        self.con.commit()

    def _on_result(self, e: dict) -> None:
        try:
            self._record(e)
        except sqlite3.OperationalError:  # losing one usage row is better than losing the answer
            log.exception("usage of this turn not recorded")
        answered = [k for k, a in self.active.items() if a.seen]  # one not seen yet gets its own turn next
        waiting = [self.active.pop(k).job for k in answered]
        stopped, self.interrupted = self.interrupted is not None, None
        refusal, self.refusal = self.refusal, None
        r = parse_result(json.dumps(e))
        self._collect_files()
        open_jobs = [j for j in waiting if jobs.get(self.con, j.id).status == "running"]
        if not open_jobs:
            if not waiting and r.ok and not stopped:  # Claude's own follow-up, e.g. background work ended
                outgoing(self.con, self.room_id, "text", r.text)
            return
        if refusal and not refusal.fallback and not stopped:
            if refusal.category in LOCAL_TAKES_OVER:
                hand_to_local(self.con, self.room_id, open_jobs, refusal)
                return
            r = replace(r, ok=False, error=f"{refusal}. Nothing else was tried.")
        elif refusal and r.ok:
            r = replace(r, text=f"⚠️ _{refusal}; {refusal.fallback} answered instead._\n\n{r.text}")
        for j in open_jobs[:-1]:  # several messages, one answer: it goes under the newest
            self.con.execute("UPDATE chat_jobs SET notified = 1 WHERE job_id = ?", (j.id,))
            jobs.finish(self.con, j.id, "(answered together with the next message)")
        if r.ok:
            jobs.finish(self.con, open_jobs[-1].id, r.text)
        else:
            jobs.fail(self.con, open_jobs[-1].id, "stopped" if stopped else r.error or "Claude gave no answer")

    def _record(self, e: dict) -> None:
        """Count the turn and the subscription's usage (total_cost_usd adds up over the process)."""
        total = float(e.get("total_cost_usd") or 0.0)
        turn = {**e, "total_cost_usd": max(0.0, total - self.cost)}
        self.cost = total
        r = parse_result(json.dumps(turn))
        with closing(audit.connect(self.audit_db)) as acon:
            usage_guard.init(acon)
            usage_guard.record(acon, f"{usage_guard.CHAT}{self.room_id[:8]}", r)
            if self.limits:
                usage_guard.record_limits(acon, "call:claude-chat", self.limits, time.time())
                acon.commit()

    def _collect_files(self) -> None:
        if not self.outbox.is_dir():
            return
        sent = self.outbox / "sent"
        for f in sorted(p for p in self.outbox.iterdir() if p.is_file()):
            sent.mkdir(exist_ok=True)
            target = sent / f"{time.strftime('%Y%m%d-%H%M%S')}-{f.name}"
            f.rename(target)
            outgoing(self.con, self.room_id, "file", str(target))

    # --- lifecycle -------------------------------------------------------------------------------------

    def _read(self, proc: subprocess.Popen) -> None:
        for line in proc.stdout:
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                self.errors = (self.errors + [line.strip()])[-5:]
                continue
            if isinstance(e, dict):
                self.events.put(e)
        self.events.put(None)  # ended

    def _kill(self) -> None:
        try:
            os.killpg(self.proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass

    def _close(self) -> None:
        """Let Claude save and exit; whatever is left of its process group is then killed."""
        try:
            self.proc.stdin.close()
            if self.active:
                self.proc.terminate()
            self.proc.wait(timeout=CLOSE_S)
        except (OSError, subprocess.TimeoutExpired):
            pass
        self._kill()
        self.proc.wait(timeout=CLOSE_S)

    def _run(self) -> None:
        with closing(sqlite3.connect(self.db, timeout=30)) as self.con:
            try:
                self._serve()
            except Exception:  # noqa: BLE001 - one chat's failure must be reported, not kill the service
                log.exception("chat %s failed", self.room_id)
                self._fail_active("internal error, see the service log")
            finally:
                if self.proc is not None:
                    self._close()

    def _serve(self) -> None:
        self.session = session(self.con, self.room_id)
        self.outbox.mkdir(parents=True, exist_ok=True)
        self.proc = self.spawn(command(self.session, self.outbox))
        threading.Thread(target=self._read, args=(self.proc,), daemon=True).start()
        busy_at = time.time()
        while not self.stop.is_set():
            self._check_cancelled()
            changed = session(self.con, self.room_id) != self.session  # new conversation or model chosen
            if changed and not self.active:
                return  # the next message starts a process with the new choice
            hold = changed or self.interrupted is not None  # new messages wait: not part of the old work
            if (not hold and self._take_new()) or self.active:
                busy_at = time.time()
            elif time.time() - busy_at > (BACKGROUND_MAX_S if self.background else IDLE_S):
                return
            try:
                e = self.events.get(timeout=POLL_S)
            except queue.Empty:
                continue
            if e is None:
                return self._ended()
            self._on_event(e)

    def _ended(self) -> None:
        """The process is gone. Expected after a kill for `stop`; otherwise tell the owner why."""
        why = " ".join(self.errors)[-300:] or f"Claude Code ended (exit {self.proc.wait(timeout=10)})"
        if "No conversation found" in why and self.active:  # its history is gone from disk: start over, once
            new_session(self.con, self.room_id)
            for a in self.active.values():
                self.con.execute("UPDATE jobs SET status = 'queued', attempts = 0 WHERE id = ? AND status = 'running'",
                                 (a.job.id,))
            self.con.commit()
            self.active.clear()
        else:
            self._fail_active(why)

    def _fail_active(self, why: str) -> None:
        for a in self.active.values():
            if jobs.get(self.con, a.job.id).status == "running":
                jobs.fail(self.con, a.job.id, why)
        self.active.clear()


def outgoing(con: sqlite3.Connection, room_id: str, kind: str, body: str) -> None:
    con.execute("INSERT INTO claude_outgoing (room_id, kind, body) VALUES (?, ?, ?)", (room_id, kind, body))
    con.commit()


def hand_to_local(con: sqlite3.Connection, room_id: str, blocked: list[jobs.Job], why: Refusal) -> int:
    """Claude's safeguards stopped these messages: the GPU model answers them instead, and the chat is told."""
    from agent.front import front_system
    from chat import memory  # imported here: chat.commands imports this module
    ids = [j.id for j in blocked]
    marks = ",".join("?" * len(ids))
    files = {Path(p).name: Path(p) for (p,) in con.execute(
        f"SELECT path FROM chat_files WHERE job_id IN ({marks}) ORDER BY id", ids) if Path(p).is_file()}
    prompt = memory.prompt(con, room_id, "\n\n".join(j.prompt for j in blocked))
    if files:
        prompt += "\n\n(The owner sent these files; they are in your workspace: " + ", ".join(files) + ")"
    folder = memory.room_folder(room_id)
    folder.mkdir(parents=True, exist_ok=True)
    job_id = jobs.submit(con, "gpu", prompt, system=front_system(claude=False), tools=True,
                         files=tuple(files.values()), shared_workspace=folder, local_only=True)
    con.execute("INSERT INTO chat_jobs (job_id, room_id, event_id, created, threaded, user_text, route, route_reason)"
                " SELECT ?, room_id, event_id, ?, 0, user_text, 'gpu', ? FROM chat_jobs WHERE job_id = ?",
                (job_id, time.time(), f"{BLOCKED}: {why.category}", ids[-1]))
    con.execute(f"UPDATE chat_jobs SET notified = 1 WHERE job_id IN ({marks})", ids)
    outgoing(con, room_id, "text", f"⛔ **{why}.** Your GPU model is working on it now.")
    for i in ids:
        jobs.fail(con, i, f"{why}; the GPU model took over (job {job_id})")
    return job_id


def rooms_waiting(con: sqlite3.Connection) -> list[str]:
    return [r for (r,) in con.execute(
        "SELECT DISTINCT c.room_id FROM jobs j JOIN chat_jobs c ON c.job_id = j.id"
        " WHERE j.status = 'queued' AND j.agent = ?", (AGENT,))]


def claim(con: sqlite3.Connection, room_id: str) -> jobs.Job | None:
    """The chat's oldest waiting message. Joined with chat_jobs: the bot writes the job first, then its chat."""
    with con:
        con.execute("BEGIN IMMEDIATE")
        row = con.execute("SELECT j.id FROM jobs j JOIN chat_jobs c ON c.job_id = j.id WHERE j.status = 'queued'"
                          " AND j.agent = ? AND c.room_id = ? ORDER BY j.id LIMIT 1", (AGENT, room_id)).fetchone()
        if row:
            con.execute("UPDATE jobs SET status = 'running', attempts = attempts + 1, updated = ? WHERE id = ?",
                        (time.time(), row[0]))
    return jobs.get(con, row[0]) if row else None


def run_forever(db: Path, audit_db: Path, outbox: Callable[[str], Path], stop: threading.Event,
                spawn: Callable[[list[str]], subprocess.Popen] | None = None) -> None:
    from chat import commands  # the chat tables; imported here: chat.commands imports this module
    rooms: dict[str, Room] = {}
    with closing(sqlite3.connect(db, timeout=30)) as con:
        commands.init(con)
        if n := jobs.requeue_orphans(con, AGENT):
            log.info("%d message(s) cut off by the last restart: running again", n)
        while not stop.is_set():
            for room_id in rooms_waiting(con):
                if room_id not in rooms or not rooms[room_id].thread.is_alive():
                    rooms[room_id] = Room(room_id, outbox(room_id), db, audit_db, spawn)
                    rooms[room_id].thread.start()
            stop.wait(POLL_S)
    for r in rooms.values():
        r.stop.set()
    for r in rooms.values():
        r.thread.join(timeout=2 * CLOSE_S + POLL_S)


def main() -> None:
    from chat.memory import room_folder
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    stop = threading.Event()
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda *_: stop.set())
    if not Path(claude_bin()).is_file():
        log.error("claude CLI not found (set LLM_CLAUDE_BIN)")
    log.info("ready")
    run_forever(jobs.DEFAULT_DB, audit.DEFAULT_DB, lambda room: room_folder(room) / "outbox", stop)


if __name__ == "__main__":
    main()
