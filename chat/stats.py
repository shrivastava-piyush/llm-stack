"""The weekly audit report for the "📊 Savings & stats" chat: savings, GPU health, work, alerts. Condensed.

Pure functions over audit.db and jobs.db, so the report can be tested without posting anything.
"""
from __future__ import annotations

import datetime as dt
import sqlite3
from dataclasses import dataclass

from agent import anomalies, telemetry

# Estimate: Claude Sonnet API list price (USD per million tokens), to express local work in money terms.
SONNET_IN_USD, SONNET_OUT_USD = 3.0, 15.0
SAMPLE_S = 60.0           # telemetry interval
UNVERIFIED = "⚠️ **I could not produce a verified result"


@dataclass(frozen=True)
class Period:
    start: float
    end: float

    def label(self) -> str:
        a, b = dt.date.fromtimestamp(self.start), dt.date.fromtimestamp(self.end - 1)
        return f"{a:%b %d} – {b:%b %d}"


def last_week(now: float) -> Period:
    """The 7 days before the most recent Monday 00:00 (local time)."""
    today = dt.datetime.fromtimestamp(now).replace(hour=0, minute=0, second=0, microsecond=0)
    monday = today - dt.timedelta(days=today.weekday())
    return Period((monday - dt.timedelta(days=7)).timestamp(), monday.timestamp())


def one(con: sqlite3.Connection, sql: str, args=()) -> tuple:
    return con.execute(sql, args).fetchone()


def fmt_tokens(n: float) -> str:
    return f"{n / 1e6:.1f}M" if n >= 1e6 else f"{n / 1e3:.0f}K"


def savings(audit: sqlite3.Connection, p: Period) -> list[str]:
    calls, tin, tout = one(audit, "SELECT COUNT(*), COALESCE(SUM(prompt_tokens), 0), COALESCE(SUM(completion_tokens), 0) "
                                  "FROM model_calls WHERE ok = 1 AND ts >= ? AND ts < ? AND (caller LIKE 'job:%' OR "
                                  "caller LIKE 'senior-step:%' OR caller = 'claude-code')", (p.start, p.end))
    usd = tin / 1e6 * SONNET_IN_USD + tout / 1e6 * SONNET_OUT_USD
    try:
        cc, cin, cout, ccost = one(audit, "SELECT COUNT(*), COALESCE(SUM(input_tokens), 0), COALESCE(SUM(output_tokens), "
                                          "0), COALESCE(SUM(cost_usd), 0) FROM claude_calls WHERE ok = 1 AND ts >= ? "
                                          "AND ts < ?", (p.start, p.end))
    except sqlite3.OperationalError:
        cc = cin = cout = ccost = 0
    return ["💰 **Savings**",
            f"- Local models: **{calls} calls**, {fmt_tokens(tin)} in / {fmt_tokens(tout)} out "
            f"(≈ **${usd:.2f}** at Claude API prices, estimate)",
            f"- Claude: **{cc} calls**, {fmt_tokens(cin)} in / {fmt_tokens(cout)} out (≈ ${ccost:.2f} of quota)"]


def gpu(audit: sqlite3.Connection, p: Period) -> list[str]:
    telemetry.init(audit)
    lines = ["🌡️ **GPU**"]
    rows = audit.execute("SELECT gpu, COUNT(*), AVG(temp_c), MAX(temp_c), AVG(power_w), AVG(util_pct) FROM gpu_samples "
                         "WHERE ts >= ? AND ts < ? GROUP BY gpu ORDER BY gpu", (p.start, p.end)).fetchall()
    if not rows:
        return lines + ["- no samples recorded this week"]
    for g, n, t_avg, t_max, w_avg, util in rows:
        hours = n * SAMPLE_S / 3600
        kwh = (w_avg or 0) * hours / 1000
        cover = 100 * n * SAMPLE_S / (p.end - p.start)
        lines.append(f"- GPU {g}: avg **{t_avg:.0f} °C**, max **{t_max:.0f} °C** · {w_avg:.0f} W avg · "
                     f"load {util:.0f} % · ≈{kwh:.1f} kWh" + (f" · samples cover {cover:.0f} % of the week"
                                                              if cover < 95 else ""))
    return lines


def work(jobs_con: sqlite3.Connection, p: Period) -> list[str]:
    done, failed = one(jobs_con, "SELECT COALESCE(SUM(status = 'done'), 0), COALESCE(SUM(status = 'failed'), 0) "
                                 "FROM jobs WHERE updated >= ? AND updated < ?", (p.start, p.end))
    routes = dict(jobs_con.execute("SELECT COALESCE(route, 'unrecorded'), COUNT(*) FROM chat_jobs WHERE created >= ? AND created < ? "
                                   "GROUP BY route", (p.start, p.end)).fetchall())
    blocked, = one(jobs_con, "SELECT COUNT(*) FROM jobs WHERE updated >= ? AND updated < ? AND result LIKE ?",
                   (p.start, p.end, UNVERIFIED + "%"))
    asked, auto = one(jobs_con, "SELECT COALESCE(SUM(status NOT IN ('auto', 'skipped')), 0), COALESCE(SUM(status = 'auto'), 0) "
                                "FROM approvals WHERE created >= ? AND created < ?", (p.start, p.end))
    route_txt = " · ".join(f"{k} {v}" for k, v in sorted(routes.items())) or "none"
    return ["🧠 **Work**",
            f"- Tasks: **{done} done**, {failed} failed · chat routes: {route_txt}",
            f"- Unverified answers blocked: {blocked} · approvals asked {asked}, automatic {auto}"]


def alerts(audit: sqlite3.Connection, p: Period) -> list[str]:
    anomalies.init(audit)
    rows = audit.execute("SELECT message FROM alerts WHERE started >= ? AND started < ? ORDER BY started",
                         (p.start, p.end)).fetchall()
    if not rows:
        return ["🚨 **Alerts:** none ✅"]
    return [f"🚨 **Alerts:** {len(rows)}"] + [f"- {m}" for (m,) in rows[:5]] + (
        [f"- … and {len(rows) - 5} more"] if len(rows) > 5 else [])


def report(audit: sqlite3.Connection, jobs_con: sqlite3.Connection, p: Period) -> str:
    parts = [f"📊 **Weekly report** · {p.label()}", "\n".join(savings(audit, p)), "\n".join(gpu(audit, p)),
             "\n".join(work(jobs_con, p)), "\n".join(alerts(audit, p))]
    return "\n\n".join(parts)
