import pytest

from tests.test_sandbox import needs_docker
from trials import complex_tasks as ct


def test_data_answers(tmp_path):
    ct.setup_sales(tmp_path)
    lines = (tmp_path / "sales.csv").read_text().splitlines()
    assert lines[0] == "date,store,sales" and len(lines) == 1 + 91 * 3
    assert ct.sales_answer()[0] == "Riverside"
    assert ct.check_sales("Riverside grew most.\nFINAL: Riverside 22.56", tmp_path)
    assert not ct.check_sales("FINAL: Hilltop 22.56", tmp_path)
    assert ct.log_answer() == ("search", 12)
    assert ct.check_log("FINAL: [search] 12", tmp_path) and not ct.check_log("FINAL: search 13", tmp_path)


def test_meeting_respects_daylight_saving():
    # US clocks moved on 2025-03-09: New York is UTC-4, London UTC+0, Kolkata UTC+5:30.
    # Common window 13:00-17:00 UTC; busy: Bob 14:30-15:30, Alice 15:30-16:30, Chandra 15:30-16:00 -> 13:00.
    assert ct.meeting_answer() == "13:00"
    assert ct.check_meeting("FINAL: 13:00 UTC", None) and not ct.check_meeting("FINAL: 14:00 UTC", None)


@needs_docker
def test_hidden_tests_pass_good_code_and_fail_bad(tmp_path):
    good = tmp_path / "good"
    good.mkdir()
    (good / "solution.py").write_text(
        "def merge_intervals(iv):\n    out = []\n    for a, b in sorted(iv):\n"
        "        if out and a <= out[-1][1]:\n            out[-1] = (out[-1][0], max(out[-1][1], b))\n"
        "        else:\n            out.append((a, b))\n    return out\n")
    assert ct.sandbox_tests(ct.MERGE_TESTS)("", good)
    bad = tmp_path / "bad"
    bad.mkdir()
    ct.setup_bugfix(bad)
    assert not ct.sandbox_tests(ct.BUGFIX_TESTS)("", bad)
    (bad / "stats_utils.py").write_text(
        "def median(xs):\n    s = sorted(xs); n = len(s)\n    return s[n // 2] if n % 2 else (s[n//2-1] + s[n//2]) / 2\n"
        "def moving_average(xs, k):\n    return [sum(xs[i:i + k]) / k for i in range(len(xs) - k + 1)]\n")
    assert ct.sandbox_tests(ct.BUGFIX_TESTS)("", bad)
