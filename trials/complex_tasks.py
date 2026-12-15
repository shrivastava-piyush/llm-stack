"""Complex routing-trial tasks: multi-step work on files in the job workspace.

Data come from fixed formulas (no randomness). Expected answers are computed here; code tasks are graded
by hidden tests run in the Docker sandbox (tools/sandbox.py), never on the host.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from tools.base import Context
from tools.sandbox import run_code

FINAL = " End your reply with a last line 'FINAL: <answer>'."

# --- c-sales: daily sales of 3 stores for 13 weeks -> weekly growth --------------------------------------
STORES = {"Northgate": (1200, 9, 3), "Riverside": (900, 14, 5), "Hilltop": (1500, 4, 7)}  # base, trend, wobble
START = date(2025, 1, 6)  # a Monday


def sales(store: str, day: int) -> int:
    base, trend, wobble = STORES[store]
    weekend = 1.3 if (START + timedelta(day)).weekday() >= 5 else 1.0
    return round((base + trend * day + wobble * ((day * 37 + len(store)) % 11)) * weekend)


def setup_sales(ws: Path) -> None:
    rows = ["date,store,sales"] + [f"{START + timedelta(d)},{s},{sales(s, d)}"
                                   for d in range(91) for s in STORES]
    (ws / "sales.csv").write_text("\n".join(rows) + "\n")


def sales_answer() -> tuple[str, float]:
    def week(s: str, w: int) -> int:  # w = 1..13
        return sum(sales(s, d) for d in range(7 * (w - 1), 7 * w))
    growth = {s: 100 * (week(s, 13) / week(s, 9) - 1) for s in STORES}
    best = max(growth, key=growth.get)
    return best, growth[best]


def check_sales(text: str, ws: Path) -> bool:
    store, g = sales_answer()
    m = re.findall(r"FINAL:\s*\**\s*([A-Za-z]+)\D*?(-?\d+\.?\d*)", text)
    return bool(m) and m[-1][0].lower() == store.lower() and abs(float(m[-1][1]) - g) <= 0.05


# --- c-log: which service logged the most errors in one hour ----------------------------------------------
SERVICES = ("auth", "billing", "search", "api")


def log_line(i: int) -> tuple[datetime, str, str]:
    t = datetime(2025, 6, 1, 8, 0, 0) + timedelta(seconds=7 * i)
    service = SERVICES[(i * i + i // 50) % 4]
    level = "ERROR" if (i * 7919 + (3 if service == "billing" else 0)) % 23 < 2 else \
        "WARN" if i % 9 == 0 else "INFO"
    return t, level, service


def setup_log(ws: Path) -> None:
    lines = []
    for i in range(3000):
        t, level, service = log_line(i)
        lines.append(f"{t:%Y-%m-%d %H:%M:%S} {level:<5} [{service}] request {i} "
                     f"{'failed: upstream timeout' if level == 'ERROR' else 'ok'}")
    (ws / "app.log").write_text("\n".join(lines) + "\n")


def log_answer() -> tuple[str, int]:
    c = Counter(s for t, lvl, s in map(log_line, range(3000)) if lvl == "ERROR" and t.hour == 10)
    (top, n), (_, second) = c.most_common(2)
    assert n > second, "the hour must have a unique top service"
    return top, n


def check_log(text: str, ws: Path) -> bool:
    service, n = log_answer()
    m = re.findall(r"FINAL:\s*\**\s*\[?([a-z]+)\]?\D*?(\d+)", text, re.I)
    return bool(m) and m[-1][0].lower() == service and int(m[-1][1]) == n


# --- c-meeting: three calendars in three time zones (US daylight saving started the day before) ----------
DAY = date(2025, 3, 10)
PEOPLE = {
    "alice": {"tz": "America/New_York", "available": ["09:00", "17:00"], "busy": [["11:30", "12:30"]]},
    "bob": {"tz": "Europe/London", "available": ["09:00", "17:00"], "busy": [["14:30", "15:30"]]},
    "chandra": {"tz": "Asia/Kolkata", "available": ["18:00", "23:00"], "busy": [["21:00", "21:30"]]},
}


def setup_meeting(ws: Path) -> None:
    (ws / "calendars.json").write_text(json.dumps({"date": DAY.isoformat(), "people": PEOPLE}, indent=1))


def meeting_answer() -> str:
    def utc(person: dict, hhmm: str) -> datetime:
        h, m = map(int, hhmm.split(":"))
        return datetime(DAY.year, DAY.month, DAY.day, h, m, tzinfo=ZoneInfo(person["tz"])).astimezone(timezone.utc)
    t = datetime(DAY.year, DAY.month, DAY.day, tzinfo=timezone.utc)
    while t.day == DAY.day:
        end = t + timedelta(hours=1)
        if all(utc(p, p["available"][0]) <= t and end <= utc(p, p["available"][1])
               and all(end <= utc(p, b0) or t >= utc(p, b1) for b0, b1 in p["busy"]) for p in PEOPLE.values()):
            return f"{t:%H:%M}"
        t += timedelta(minutes=15)
    raise AssertionError("no common slot")


def check_meeting(text: str, ws: Path) -> bool:
    m = re.findall(r"FINAL:\s*\**\s*(\d{1,2}):(\d{2})", text)
    return bool(m) and f"{int(m[-1][0]):02d}:{m[-1][1]}" == meeting_answer()


# --- c-code / c-bugfix: graded by hidden tests in the sandbox ---------------------------------------------
MERGE_TESTS = """
from solution import merge_intervals as f
assert f([]) == []
assert f([(5, 7), (1, 3), (2, 4)]) == [(1, 4), (5, 7)]
assert f([(1, 2), (2, 3)]) == [(1, 3)]            # touching intervals merge
assert f([(1, 10), (2, 3), (4, 5)]) == [(1, 10)]  # nested
assert f([(3, 3)]) == [(3, 3)]
data = [(1, 5)]
f(data); assert data == [(1, 5)]                  # input not modified
print("PASS")
"""

BUGGY = '''"""Small statistics helpers."""


def median(xs):
    s = sorted(xs)
    return s[len(s) // 2]


def moving_average(xs, k):
    """Averages of each window of k consecutive values."""
    return [sum(xs[i:i + k]) / k for i in range(len(xs) - k)]
'''

BUGFIX_TESTS = """
from stats_utils import median, moving_average
assert median([3, 1, 2]) == 2
assert median([4, 1, 3, 2]) == 2.5
assert moving_average([1, 2, 3, 4], 2) == [1.5, 2.5, 3.5]
assert moving_average([5], 1) == [5.0]
assert moving_average([1, 2], 3) == []
print("PASS")
"""


def setup_bugfix(ws: Path) -> None:
    (ws / "stats_utils.py").write_text(BUGGY)


def sandbox_tests(tests: str):
    def check(text: str, ws: Path) -> bool:
        r = run_code(tests, Context(ws), timeout_s=60)
        return r.exit_code == 0 and r.output.strip().endswith("PASS")
    return check


COMPLEX = [
    ("c-sales", "sales.csv has daily sales per store. Using calendar weeks starting on the first date in the "
     "file (week 1 = days 1-7), which store had the highest growth in weekly sales from week 9 to week 13, and "
     "what was that growth in percent (2 decimals)?" + FINAL.replace("<answer>", "<store> <percent>"),
     setup_sales, check_sales),
    ("c-log", "app.log is a service log. Between 10:00:00 and 10:59:59, which service logged the most ERROR "
     "lines, and how many?" + FINAL.replace("<answer>", "<service> <count>"), setup_log, check_log),
    ("c-meeting", "calendars.json has three people's availability and busy times for one day, each in their own "
     "local time zone (IANA names). Find the earliest 1-hour meeting, starting on a 15-minute mark, that fits "
     "everyone's availability and avoids all busy times. Give its start in UTC."
     + FINAL.replace("<answer>", "<HH:MM> UTC"), setup_meeting, check_meeting),
    ("c-code", "Write solution.py in the workspace with a function merge_intervals(intervals) that takes a list "
     "of (start, end) integer tuples in any order and returns a new sorted list of tuples where overlapping or "
     "touching intervals are merged. Test it before you finish.", None, sandbox_tests(MERGE_TESTS)),
    ("c-bugfix", "Users report wrong results from stats_utils.py in the workspace. Find and fix the bugs in "
     "place, keeping the function names and signatures. Test your fix.", setup_bugfix,
     sandbox_tests(BUGFIX_TESTS)),
]
