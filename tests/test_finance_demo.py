import math

import pytest

from trials.finance_demo import CLOSES, check, expected, write_csv


def test_expected_by_hand():
    e = expected()
    assert e["cagr_pct"] == pytest.approx(100 * (math.sqrt(1.34) - 1))  # 134/100 over 2 years
    assert e["max_drawdown_pct"] == pytest.approx(12.5)                 # 112 -> 98
    r = [b / a - 1 for a, b in zip(CLOSES, CLOSES[1:])]                # two-pass sample stdev
    m = sum(r) / len(r)
    assert e["ann_vol_pct"] == pytest.approx(100 * math.sqrt(sum((x - m) ** 2 for x in r) / 23 * 12))


def test_csv(tmp_path):
    lines = write_csv(tmp_path / "p.csv").read_text().splitlines()
    assert lines[:2] == ["month,close", "2023-12,100.0"] and lines[-1] == "2025-12,134.0" and len(lines) == 26


def test_check():
    good = 'Done. {"cagr_pct": 15.76, "max_drawdown_pct": 12.5, "ann_vol_pct": 13.03}'
    assert all(ok for *_, ok in check(good).values())
    bad = check('{"cagr_pct": 17.0, "max_drawdown_pct": "12.5"}')
    assert bad["cagr_pct"][2] is False and bad["max_drawdown_pct"][0] is None and bad["ann_vol_pct"][0] is None
    assert not any(ok for *_, ok in check("no json").values())
