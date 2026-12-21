import itertools
import sqlite3

import pytest

from agent import approvals as ap
from tools.base import Context, Registry
from tools.host import HOST_TOOLS, human, parse_du


@pytest.fixture
def con():
    c = sqlite3.connect(":memory:")
    ap.init(c)
    return c


def test_request_announce_decide(con):
    a = ap.request(con, 7, "rm -rf ~/.cache/pip", "frees 3 GiB")
    b = ap.request(con, 8, "docker image prune -f", "old images")
    assert [x.id for x in ap.pending_unannounced(con)] == [a, b]
    ap.mark_announced(con, a)
    assert [x.id for x in ap.pending_unannounced(con)] == [b]
    assert ap.decide_oldest(con, True).command == "rm -rf ~/.cache/pip"   # oldest first
    assert ap.decide_oldest(con, False).status == "denied"
    assert ap.decide_oldest(con, True) is None and not ap.has_pending(con)


def test_wait_returns_decision_or_expires(con):
    a = ap.request(con, 1, "x", "y")
    ticks = itertools.count(0, 1)
    sleeps = []
    def sleep(_):  # the owner answers during the second wait
        sleeps.append(1)
        if len(sleeps) == 2:
            ap.decide_oldest(con, True)
    assert ap.wait(con, a, timeout_s=100, clock=lambda: next(ticks), sleep=sleep) == "approved"
    b = ap.request(con, 2, "x", "y")
    assert ap.wait(con, b, timeout_s=3, clock=lambda: next(ticks), sleep=lambda _: None) == "expired"
    assert not ap.has_pending(con)


def test_run_command_only_after_approval(tmp_path):
    reg = Registry(HOST_TOOLS)
    target = tmp_path / "junk.txt"
    target.write_text("x")
    cmd = {"command": f"rm {target} && echo removed", "reason": "test"}
    asked = []
    deny = Context(tmp_path, approve=lambda c, r: asked.append((c, r)) or "denied")
    assert reg.call("run_command", cmd, deny).startswith("not run: the owner said no")
    assert target.exists() and asked == [(cmd["command"], "test")]
    assert reg.call("run_command", cmd, Context(tmp_path)) == "error: no owner available to approve commands here"
    assert reg.call("run_command", cmd, Context(tmp_path, approve=lambda c, r: "approved")) == "exit 0\nremoved"
    assert not target.exists()


def test_disk_usage(tmp_path):
    (tmp_path / "big").mkdir()
    (tmp_path / "big" / "f").write_bytes(b"x" * 300_000)
    (tmp_path / "small").mkdir()
    out = Registry(HOST_TOOLS).call("disk_usage", {"path": str(tmp_path)}, Context(tmp_path)).splitlines()
    assert out[0].endswith(str(tmp_path)) and out[1].endswith("/big")
    assert parse_du("12\t/a\n900\t/b\nbad line\n", top=1) == [(900, "/b")]
    assert (human(5), human(2048), human(3 * 2**20)) == ("5 KiB", "2.0 MiB", "3.0 GiB")


def test_read_only_and_low_risk_run_without_asking(tmp_path):
    reg = Registry(HOST_TOOLS)
    logged = []
    ctx = Context(tmp_path, approve=lambda c, r: pytest.fail("must not ask"), log_auto=lambda c, r: logged.append((c, r)))
    assert reg.call("run_command", {"command": "uname -s", "reason": "which OS"}, ctx) == "exit 0\nLinux"
    assert logged == [("uname -s", "read: which OS")]
    asked = []
    risky = Context(tmp_path, approve=lambda c, r: asked.append(c) or "denied")
    assert reg.call("run_command", {"command": "uname -s; touch x", "reason": "x"}, risky).startswith("not run")
    assert asked == ["uname -s; touch x"]


def test_yes_all_approves_the_rest_of_that_job_only(con):
    first = ap.request(con, 7, "rm -rf ~/Downloads/old", "space")
    other_job = ap.request(con, 8, "kill 99", "stuck")
    a = ap.decide_oldest(con, True, rest_of_job=True)
    assert a.id == first and a.status == "approved"
    later = ap.request(con, 7, "rm ~/x.log", "space")
    assert ap._get(con, later).status == "approved" and not any(x.id == later for x in ap.pending_unannounced(con))
    assert ap._get(con, other_job).status == "pending"
    ap.log_auto(con, 7, "df -h", "read")
    assert ap._get(con, later + 1).status == "auto" and ap.pending_unannounced(con)[0].id == other_job



def test_requests_without_a_job_are_refused(con):
    with pytest.raises(ValueError):
        ap.request(con, None, "kill 1", "trial step")
    assert not ap.has_pending(con)


def test_one_yes_covers_the_tasks_ordinary_changes_but_not_risky_ones(con):
    ap.request(con, 7, "kill 99", "stuck")
    ap.decide_oldest(con, True)
    assert ap._get(con, ap.request(con, 7, "mkdir x", "r")).status == "approved"
    risky = ap.request(con, 7, "rm -rf ~/x", "r", risky=True)
    assert ap._get(con, risky).status == "pending"
    ap.decide_oldest(con, True)  # yes to that one only
    assert ap._get(con, ap.request(con, 7, "rm ~/y", "r", risky=True)).status == "pending"
    ap.decide_oldest(con, True, rest_of_job=True)
    assert ap._get(con, ap.request(con, 7, "rm ~/z", "r", risky=True)).status == "approved"
    assert ap._get(con, ap.request(con, 8, "mkdir x", "r")).status == "pending"  # another task


def test_a_no_grants_nothing(con):
    ap.request(con, 7, "kill 99", "stuck")
    ap.decide_oldest(con, False)
    assert ap._get(con, ap.request(con, 7, "mkdir x", "r")).status == "pending"


def test_an_unanswered_request_is_not_repeated_in_the_same_job(con):
    """2026-12-19: three unanswered download requests took a whole 30-minute task."""
    a = ap.request(con, 118, "curl -L https://x/a.gz -o data/a.gz", "data")
    ticks = itertools.count(0, 1)
    assert ap.wait(con, a, timeout_s=2, clock=lambda: next(ticks), sleep=lambda _: None) == "expired"
    b = ap.request(con, 118, "curl -L https://x/a.gz -o /tmp/a.gz", "again")
    no_sleep = lambda _: pytest.fail("must not wait")  # noqa: E731
    assert ap.wait(con, b, sleep=no_sleep) == "skipped" and not ap.has_pending(con)
    c = ap.request(con, 119, "curl -L https://x/a.gz -o data/a.gz", "the owner's next question may ask")
    assert [x.id for x in ap.pending_unannounced(con)][-1] == c
    assert "without" in ap.refusal("skipped") and "away" in ap.refusal("expired")


def test_a_no_stops_that_command_and_two_noes_stop_all(con):
    ap.request(con, 1, "rm  a", "x")
    ap.decide_oldest(con, False)
    ap.request(con, 1, "rm a", "same command")
    assert not ap.has_pending(con)
    ap.request(con, 1, "rm b", "another one may ask")
    assert ap.decide_oldest(con, False).command == "rm b"
    ap.request(con, 1, "rm c", "x")
    assert not ap.has_pending(con)


def test_yes_all_still_wins(con):
    ap.request(con, 1, "rm a", "x")
    ap.decide_oldest(con, False)
    ap.request(con, 1, "rm b", "x")
    ap.decide_oldest(con, True, rest_of_job=True)
    n = ap.request(con, 1, "rm a", "x")
    assert ap.wait(con, n) == "approved"
