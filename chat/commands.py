"""Chat commands for the Matrix bot (plan §8): pure logic, no Matrix code, so it is testable.

Messages from the owner:
  help | status | jobs | cancel <id>
  anything else: goes to the front agent (agent/front.py), which picks the model itself; direct reply,
  recent turns as context, tools available. The owner never chooses a model.
Messages run through the job queue (one audited path) and are tracked in `chat_jobs` (same SQLite file),
with the route and its reason, so the bot can answer after a restart and the routing can be checked.
"""
from __future__ import annotations

import re
import sqlite3
import time
from pathlib import Path
from collections.abc import Callable
from dataclasses import dataclass

from contextlib import closing

from agent import approvals, audit, claude_chat, jobs, usage_guard
from agent import verify
from agent.front import front_system, route
from chat import claude_mode as full_claude
from chat import memory, voice
from tools.policy import classify, effect

HELP = """Just type: the assistant picks the right model and tools itself.
Each chat is its own project (history, notes, files). Start another one with: new <name>
Commands:
  new <name>     start a new chat (project)
  status         local models and today's use
  jobs           recent jobs
  cancel <id>    cancel a queued or running job
Claude: the 🟣 Claude chat is a full Claude Code session on the PC. In any other chat:
  claude, <message>   Claude answers this one message
  claude on | off     make this chat a full Claude session too, or back
Voice: answers over 30 words come as a voice message.
  text                the last answer in writing ("... in text" in a question works too)
  voice on | off      voice for long answers in this chat
  private on | off    this chat never uses Claude: only the models on this PC
The 🟢 GPU tasks chat: one-off tasks for the models on this PC (each message stands alone), never Claude.
  claude budget       Claude usage and limits; change with e.g.
                      claude budget week 90 | 5h 95 | burst 30   (percent)"""


NOT_YET = {"review", "power"}  # planned commands (§8), not built yet
MAX_REPLY_CHARS = 30_000       # Matrix events are limited to 64 KiB
CHAT_RATE_LIMIT = (30, 600.0)  # messages: at most 30 per 10 minutes

SCHEMA = """
CREATE TABLE IF NOT EXISTS chat_jobs (
    job_id INTEGER PRIMARY KEY,
    room_id TEXT NOT NULL,
    event_id TEXT NOT NULL,      -- the owner's message: answers go in its thread
    created REAL NOT NULL,
    notified INTEGER NOT NULL DEFAULT 0,
    threaded INTEGER NOT NULL DEFAULT 1,  -- 1: background job (thread answer), 0: chat (direct reply)
    user_text TEXT,                        -- the owner's message as typed (chat history)
    route TEXT,                            -- agent the front router chose
    route_reason TEXT                      -- why (agent/front.py)
)"""
FILES_SCHEMA = """
CREATE TABLE IF NOT EXISTS chat_files (
    id INTEGER PRIMARY KEY,
    room_id TEXT NOT NULL,
    path TEXT NOT NULL,     -- saved copy in the bot's inbox
    created REAL NOT NULL,
    job_id INTEGER          -- set when a message used it
)"""
FILE_WINDOW_S = 3600.0  # files sent in the last hour go with the next message
MODE_SCHEMA = """
CREATE TABLE IF NOT EXISTS chat_modes (
    room_id TEXT PRIMARY KEY,
    claude INTEGER NOT NULL DEFAULT 0,  -- 1: every message in this chat goes to Claude (owner's choice)
    voice INTEGER,                      -- 0: long answers stay text; 1 or not set: spoken (chat/voice.py)
    private INTEGER                     -- 1: nothing in this chat is sent to Claude; 2: and it can't be turned off
)"""
COLUMNS = {"threaded": "INTEGER NOT NULL DEFAULT 1", "user_text": "TEXT",  # added after the first version
           "route": "TEXT", "route_reason": "TEXT"}


@dataclass(frozen=True)
class Outgoing:
    text: str
    job_id: int | None = None    # set when the message created a job
    quiet: bool = False          # nothing to send now (chat: the answer comes when the job ends)
    new_room: str | None = None  # the bot should create a chat with this name


YES, NO = {"yes", "y", "approve"}, {"no", "n", "deny"}  # not "ok": the owner says it in passing
YES_ALL = {"yes all", "yes to all", "approve all"}       # approve the rest of that job too


def init(con: sqlite3.Connection) -> None:
    jobs.init(con)
    approvals.init(con)
    memory.init(con)
    claude_chat.init(con)
    con.execute(FILES_SCHEMA)
    con.execute(MODE_SCHEMA)
    have = {row[1] for row in con.execute("PRAGMA table_info(chat_modes)")}
    for col in {"voice", "private"} - have:
        try:
            con.execute(f"ALTER TABLE chat_modes ADD COLUMN {col} INTEGER")
        except sqlite3.OperationalError:  # another service added it at the same moment
            pass
    con.execute(SCHEMA)
    have = {row[1] for row in con.execute("PRAGMA table_info(chat_jobs)")}
    for col, decl in COLUMNS.items():
        if col not in have:
            con.execute(f"ALTER TABLE chat_jobs ADD COLUMN {col} {decl}")
    con.commit()


def recent_message_count(con: sqlite3.Connection, now: float, window_s: float) -> int:
    return con.execute("SELECT COUNT(*) FROM chat_jobs WHERE created >= ?", (now - window_s,)).fetchone()[0]


def handle(con: sqlite3.Connection, text: str, room_id: str, event_id: str,
           status: Callable[[], str], health: Callable[[str], str], now: float | None = None) -> Outgoing:
    """Reply to one owner message: a command, or a front-agent job (answered when it ends)."""
    now = time.time() if now is None else now
    msg = text.strip()
    word = msg.split(maxsplit=1)[0].lower() if msg else ""
    plain = msg.lower().rstrip(".!")
    if plain in ("voice on", "voice off"):
        set_voice(con, room_id, plain == "voice on")
        return Outgoing(f"🔊 **Voice on**: answers over {voice.MAX_TEXT_WORDS} words come as a voice message."
                        if plain == "voice on" else "💬 **Voice off**: all answers here are text.")
    if plain in ("text", "full text", "text please", "as text", "in text"):
        return Outgoing(last_answer(con, room_id) or "There is no earlier answer in this chat.")
    if plain in ("private on", "private off"):
        return Outgoing(private_command(con, room_id, plain == "private on"))
    if private(con, room_id) and (plain == "claude on" or ASK_CLAUDE.match(msg)):
        return Outgoing("🔒 This chat is private, so I did not send that to Claude. Use **private off** first.")
    if claude_mode(con, room_id) and plain not in ("claude off", "claude on", "status", "jobs") \
            and not plain.startswith("claude budget"):
        reply = full_claude.command(con, room_id, msg, now)
        return Outgoing(reply) if reply is not None else to_claude(con, msg, room_id, event_id, now)
    if word in ("", "help", "?"):
        return Outgoing(HELP)
    if word == "status":
        return Outgoing(status())
    if word == "jobs":
        return Outgoing(job_list(con))
    if word == "cancel":
        arg = msg.split(maxsplit=1)[1:] or [""]
        if not arg[0].isdigit():
            return Outgoing("usage: cancel <job id>")
        return Outgoing(f"job {arg[0]} cancelled" if jobs.cancel(con, int(arg[0]))
                        else f"job {arg[0]}: nothing to cancel")
    answer = msg.lower().rstrip(".!")
    room_jobs = [j for (j,) in con.execute("SELECT job_id FROM chat_jobs WHERE room_id = ?", (room_id,))]
    a = (approvals.decide_oldest(con, answer in YES | YES_ALL, rest_of_job=answer in YES_ALL, job_ids=room_jobs)
         if answer in YES | NO | YES_ALL else None)  # only this chat's requests
    if a is not None:
        extra = " (and the rest of this job)" if answer in YES_ALL and a.status == "approved" else ""
        return Outgoing(f"{'Approved, running' if a.status == 'approved' else 'Denied, not running'}: "
                        f"{a.command}{extra}")
    if msg.lower().rstrip(".!") in ("claude on", "claude off"):
        on = msg.lower().rstrip(".!").endswith("on")
        set_claude_mode(con, room_id, on)
        return Outgoing("🟣 **Claude mode on**: this chat is now a full Claude Code session on your PC. Type **help** "
                        "for its commands; turn off with **claude off**."
                        if on else "⚪ **Claude mode off**: the assistant picks the model again.")
    if msg.lower().startswith("claude budget"):
        return Outgoing(budget_command(msg[len("claude budget"):]))
    if word == "new":
        name = msg.split(maxsplit=1)[1].strip()[:60] if len(msg.split(maxsplit=1)) > 1 else ""
        return Outgoing("usage: new <name>") if not name else Outgoing("", new_room=name)
    if word in NOT_YET:
        return Outgoing(f"'{word}' is planned but not built yet")
    limit, window = CHAT_RATE_LIMIT
    if recent_message_count(con, now, window) >= limit:
        return Outgoing(f"rate limit: at most {limit} messages per {window / 60:.0f} minutes")
    asked = ASK_CLAUDE.match(msg)
    if asked and msg[asked.end():].strip():
        msg = msg[asked.end():].strip()
    why = "owner asked for Claude" if asked else None
    local_only = private(con, room_id)
    senior = not local_only and (why is not None or wants_senior(con, room_id, msg))
    prompt = msg if locked(con, room_id) else memory.prompt(con, room_id, msg)  # 🟢 GPU tasks: one-off
    files = pending_files(con, room_id, now)
    if files:
        prompt += "\n\n(The owner sent these files; they are in your workspace: " + \
            ", ".join(p.name for _, p in files) + ")"
    r = route(len(prompt), health)
    try:
        folder = memory.room_folder(room_id)
        folder.mkdir(parents=True, exist_ok=True)
        job_id = jobs.submit(con, r.agent, prompt, system=front_system(claude=not local_only), tools=True,
                             files=tuple(p for _, p in files), shared_workspace=folder, senior=senior,
                             owner_claude=why is not None, local_only=local_only)
    except (OSError, ValueError) as e:
        return Outgoing(f"could not attach the files: {e}")
    con.executemany("UPDATE chat_files SET job_id = ? WHERE id = ?", [(job_id, i) for i, _ in files])
    con.execute("INSERT INTO chat_jobs (job_id, room_id, event_id, created, threaded, user_text, route, route_reason)"
                " VALUES (?,?,?,?,0,?,?,?)", (job_id, room_id, event_id, now, msg, "claude" if senior else r.agent,
                                              why or ("analysis or pushback" if senior else r.reason)
                                              + ("; private" if local_only else "")))
    con.commit()
    return Outgoing("", job_id, quiet=True)


def to_claude(con: sqlite3.Connection, msg: str, room_id: str, event_id: str, now: float) -> Outgoing:
    """A message for this chat's Claude Code session. It remembers the chat itself, so only the text is sent."""
    limit, window = CHAT_RATE_LIMIT
    if recent_message_count(con, now, window) >= limit:
        return Outgoing(f"rate limit: at most {limit} messages per {window / 60:.0f} minutes")
    asked = ASK_CLAUDE.match(msg)
    prompt = text = msg[asked.end():].strip() or msg if asked else msg
    files = pending_files(con, room_id, now)
    if files:
        prompt += "\n\n(Files the owner just sent: " + ", ".join(str(p) for _, p in files) + ")"
    job_id = jobs.submit(con, claude_chat.AGENT, prompt)
    con.executemany("UPDATE chat_files SET job_id = ? WHERE id = ?", [(job_id, i) for i, _ in files])
    con.execute("INSERT INTO chat_jobs (job_id, room_id, event_id, created, threaded, user_text, route, route_reason)"
                " VALUES (?,?,?,?,0,?,'claude','Claude chat')", (job_id, room_id, event_id, now, text))
    con.commit()
    return Outgoing("", job_id, quiet=True)


def set_claude_mode(con: sqlite3.Connection, room_id: str, on: bool) -> None:
    con.execute("INSERT INTO chat_modes (room_id, claude) VALUES (?, ?) ON CONFLICT(room_id) DO UPDATE SET"
                " claude = excluded.claude", (room_id, int(on)))
    con.commit()


ASK_CLAUDE = re.compile(r"^(?:@?claude\s*[,:]|@claude\b|(?:ask|hey|hi) claude\b[,:]?)\s*", re.I)  # "claude, ..."


BUDGET_KEYS = {"week": "week_max", "weekly": "week_max", "5h": "five_hour_max", "5-hour": "five_hour_max",
               "burst": "burst"}


def budget_command(args: str) -> str:
    """Show or change the Claude budget (agent/usage_guard.py): 'week 90', '5h 95', 'burst 30' (percent)."""
    from dataclasses import replace
    b = usage_guard.load_budget()
    words = args.lower().replace("%", " ").split()
    if words:
        if len(words) != 2 or words[0] not in BUDGET_KEYS or not words[1].replace(".", "", 1).isdigit() \
                or not 0 <= float(words[1]) <= 100:
            return "usage: claude budget week <0-100> | 5h <0-100> | burst <0-100>"
        b = replace(b, **{BUDGET_KEYS[words[0]]: float(words[1]) / 100})
        usage_guard.save_budget(b)
    with closing(audit.connect()) as acon:
        usage_guard.init(acon)
        state = usage_guard.summary(acon, budget=b)
    return (f"💳 **Claude budget**{' updated' if words else ''}\n\n- {state}\n"
            f"- Automatic hand-offs: up to {b.week_max:.0%} of the week, unlocked evenly over the week "
            f"+ {b.burst:.0%} early\n- Your direct asks (claude, …): only the caps "
            f"({b.week_max:.0%} week, {b.five_hour_max:.0%} per 5 h)")


def set_voice(con: sqlite3.Connection, room_id: str, on: bool) -> None:
    con.execute("INSERT INTO chat_modes (room_id, voice) VALUES (?, ?) ON CONFLICT(room_id) DO UPDATE SET"
                " voice = excluded.voice", (room_id, int(on)))
    con.commit()


def private_command(con: sqlite3.Connection, room_id: str, on: bool) -> str:
    if on and claude_mode(con, room_id):
        return "This chat is Claude itself, so it can't be private. Make another one with **new <name>** and say **private on** there."
    if not on and locked(con, room_id):
        return "🔒 This chat is only for the models on this PC, so it stays private. Use another chat for Claude."
    set_private(con, room_id, on)
    return ("🔒 **Private on**: from now on only the models on this PC answer here, never Claude. Web searches still "
            "go out to the internet." if on else
            "🔓 **Private off**: Claude can be used here again, and it then sees this chat's recent messages and notes.")


def set_private(con: sqlite3.Connection, room_id: str, on: bool, locked: bool = False) -> None:
    """locked: can't be turned off from the chat, and each message is a one-off task (no earlier messages go
    with it): the 🟢 GPU tasks chat."""
    con.execute("INSERT INTO chat_modes (room_id, private) VALUES (?, ?) ON CONFLICT(room_id) DO UPDATE SET"
                " private = excluded.private", (room_id, 2 if locked else int(on)))
    con.commit()


def locked(con: sqlite3.Connection, room_id: str) -> bool:
    row = con.execute("SELECT private FROM chat_modes WHERE room_id = ?", (room_id,)).fetchone()
    return bool(row and row[0] == 2)


def private(con: sqlite3.Connection, room_id: str) -> bool:
    row = con.execute("SELECT private FROM chat_modes WHERE room_id = ?", (room_id,)).fetchone()
    return bool(row and row[0])


def voice_setting(con: sqlite3.Connection, room_id: str) -> bool | None:
    """The chat's voice choice; None: never set (long answers are spoken)."""
    row = con.execute("SELECT voice FROM chat_modes WHERE room_id = ?", (room_id,)).fetchone()
    return None if row is None or row[0] is None else bool(row[0])


def last_answer(con: sqlite3.Connection, room_id: str) -> str | None:
    row = con.execute("SELECT j.result FROM chat_jobs c JOIN jobs j ON j.id = c.job_id WHERE c.room_id = ? AND "
                      "j.status = 'done' ORDER BY c.job_id DESC LIMIT 1", (room_id,)).fetchone()
    return row[0][:MAX_REPLY_CHARS] if row and row[0] else None


def claude_mode(con: sqlite3.Connection, room_id: str) -> bool:
    row = con.execute("SELECT claude FROM chat_modes WHERE room_id = ?", (room_id,)).fetchone()
    return bool(row and row[0])


RETRY = re.compile(r"\b(?:try again|retry|redo|dig deeper|go deeper|look (?:again|deeper)|check again|"
                   r"double[- ]check|are you sure|(?:that'?s|that is|this is|it'?s|you'?re|you are) (?:wrong|not right|"
                   r"incorrect|not correct|not true)|wrong answer|incorrect|not correct|makes no sense|"
                   r"doesn'?t make sense|not what i asked|(?:is|how is) (?:this|that|it) real|not (?:a )?real|"
                   r"real (?:back ?test|backtest|bad test|analysis|data|work)|actual (?:analysis|data|work|back ?test)|"
                   r"don'?t just|why (?:are|did) you just|made (?:it|that|this) up)\b", re.I)
ANALYSIS = verify.ANALYSIS  # analysis work goes to Claude to plan and check (agent/verify.py)
ADMITTED = re.compile(r"\b(?:you'?re right|you are right|i apologi[sz]e|my mistake|i was wrong|sorry for the confusion)",
                      re.I)


def wants_senior(con: sqlite3.Connection, room_id: str, msg: str) -> bool:
    """Routing rule (owner decisions): analysis work (backtests, strategies, forecasts, code), pushback on an
    answer in this chat (retry, dig deeper, 'that's wrong', 'is this real'), or a last answer that admitted a
    mistake -> the message goes to Claude (which plans, checks and hands hands-on steps to the local agent)."""
    last = con.execute("SELECT j.result FROM chat_jobs c JOIN jobs j ON j.id = c.job_id WHERE c.room_id = ? "
                       "AND j.status = 'done' ORDER BY c.job_id DESC LIMIT 1", (room_id,)).fetchone()
    if ANALYSIS.search(msg):
        return True
    if last is None:
        return False
    return bool(RETRY.search(msg)) or bool(ADMITTED.search((last[0] or "")[:300]))


def add_file(con: sqlite3.Connection, room_id: str, path: Path, now: float | None = None) -> str:
    """A file the owner sent: kept for their next message."""
    con.execute("INSERT INTO chat_files (room_id, path, created) VALUES (?, ?, ?)",
                (room_id, str(path), time.time() if now is None else now))
    con.commit()
    return f"Got it: {path.name}. What should I do with it?"


def pending_files(con: sqlite3.Connection, room_id: str, now: float) -> list[tuple[int, Path]]:
    rows = con.execute("SELECT id, path FROM chat_files WHERE room_id = ? AND job_id IS NULL AND created >= ?"
                       " ORDER BY id", (room_id, now - FILE_WINDOW_S)).fetchall()
    return [(i, Path(p)) for i, p in rows if Path(p).is_file()]


def approval_prompt(a: approvals.Approval) -> str:
    fence = "````" if "```" in a.command else "```"
    risky = classify(a.command) == "risky"
    covers = ("This one can't be undone or touches private data, so I ask each time. **yes all** stops that for "
              "this task.") if risky else "One **yes** covers the rest of this task."
    return (f"🔐 **OK to do this?** {effect(a.command)}\n\n**Why:** {a.reason}\n\nReply **yes** or **no**. {covers} "
            f"No answer in {approvals.WAIT_S / 60:.0f} min means no, and I finish without it.\n\nExact command:\n{fence}\n{a.command}\n{fence}")


def job_list(con: sqlite3.Connection, n: int = 10) -> str:
    rows = con.execute("SELECT id, agent, status, substr(prompt, 1, 60) FROM jobs ORDER BY id DESC LIMIT ?",
                       (n,)).fetchall()
    if not rows:
        return "no jobs yet"
    return "\n".join(f"{i}  {a}  {s}  {p.replace(chr(10), ' ')}" for i, a, s, p in rows)


@dataclass(frozen=True)
class Finished:
    job_id: int
    room_id: str
    event_id: str
    text: str
    threaded: bool
    speak: bool = False  # a long answer from a model: goes out as voice


def finished(con: sqlite3.Connection) -> list[Finished]:
    """Chat jobs that ended (done / failed / cancelled) and are not reported yet."""
    rows = con.execute(
        "SELECT c.job_id, c.room_id, c.event_id, c.threaded FROM chat_jobs c JOIN jobs j ON j.id = c.job_id"
        " WHERE c.notified = 0 AND j.status IN ('done', 'failed', 'cancelled') ORDER BY c.job_id").fetchall()
    out = []
    for job_id, room_id, event_id, threaded in rows:
        job = jobs.get(con, job_id)
        question, reason = (x or "" for x in con.execute(
            "SELECT user_text, route_reason FROM chat_jobs WHERE job_id = ?", (job_id,)).fetchone())
        speak = False
        if job.status == "done":
            text = job.result or ""
            speak = voice_setting(con, room_id) is not False and voice.wanted(text, question)
            if reason.startswith(claude_chat.BLOCKED):
                text = f"🖥️ _From your GPU model, not checked by Claude._\n\n{text}"
            if len(text) > MAX_REPLY_CHARS:
                text = text[:MAX_REPLY_CHARS] + f"\n\n[cut at {MAX_REPLY_CHARS} characters]"
        elif job.agent == claude_chat.AGENT:
            text = "✋ Stopped." if job.status == "cancelled" else f"⚠️ {job.error or 'Claude gave no answer.'}"
        else:
            text = f"job {job_id} {job.status}" + (f": {job.error}" if job.error else "")
        out.append(Finished(job_id, room_id, event_id, text, bool(threaded), speak))
    return out


def job_room(con: sqlite3.Connection, job_id: int) -> str | None:
    """The chat a job came from (approval requests go back there)."""
    row = con.execute("SELECT room_id FROM chat_jobs WHERE job_id = ?", (job_id,)).fetchone()
    return row[0] if row else None


def mark_notified(con: sqlite3.Connection, job_id: int) -> None:
    con.execute("UPDATE chat_jobs SET notified = 1 WHERE job_id = ?", (job_id,))
    con.commit()
