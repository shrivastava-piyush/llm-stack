import pytest

from tools import market
from tools.base import Context, ToolError

NASDAQ_ROWS = {"data": {"tradesTable": {"rows": [
    {"date": "12/14/2026", "close": "$28.42", "volume": "15,897,380", "open": "$29.665", "high": "$29.75", "low": "$28.40"},
    {"date": "12/11/2026", "close": "$29.46", "volume": "N/A", "open": "$29", "high": "$30", "low": "$28.9"},
    {"date": "12/10/2026", "close": "$29.11", "volume": "9,000", "open": "$29", "high": "$29.5", "low": "$28.8"}]}}}


def test_price_rows_are_parsed_sorted_and_bad_rows_dropped():
    rows = market.price_rows(NASDAQ_ROWS)
    assert [r["date"] for r in rows] == ["2026-12-10", "2026-12-14"]
    assert rows[-1] == {"date": "2026-12-14", "open": 29.665, "high": 29.75, "low": 28.40, "close": 28.42,
                        "volume": 15897380}


def test_price_history_retries_refused_dates_and_saves_csv(tmp_path, monkeypatch):
    calls = []
    def fake(url):
        calls.append(url)
        return {"data": None} if len(calls) == 1 else NASDAQ_ROWS
    monkeypatch.setattr(market, "get_json", fake)
    ctx = Context(tmp_path)
    out = market.price_history({"ticker": "ccl", "start": "2026-12-01", "end": "2026-12-15"}, ctx)
    assert "saved 2 trading days of CCL" in out and len(calls) == 2 and "web" in ctx.flags
    assert (tmp_path / "data/CCL_daily.csv").read_text().splitlines()[0] == "date,open,high,low,close,volume"


def test_bad_arguments():
    with pytest.raises(ToolError):
        market.price_history({"ticker": "rm -rf"}, Context("."))
    with pytest.raises(ToolError):
        market.price_history({"ticker": "CCL", "start": "yesterday"}, Context("."))


def test_sec_earnings_dates_keep_item_202_8ks_only():
    subs = {"filings": {"recent": {"form": ["8-K", "8-K", "10-Q", "8-K"],
                                   "items": ["2.02,9.01", "5.02", "", "2.02"],
                                   "filingDate": ["2026-09-29", "2026-08-01", "2026-07-01", "2026-06-23"]}}}
    assert market.sec_earnings_dates(subs) == ["2026-06-23", "2026-09-29"]


def test_earnings_dates_join_eps_details(tmp_path, monkeypatch):
    def fake(url):
        if "efts" in url:
            return {"hits": {"hits": [{"_id": "815097", "_source": {"tickers": "CCL"}}]}}
        if "submissions" in url:
            return {"filings": {"recent": {"form": ["8-K"], "items": ["2.02"], "filingDate": ["2026-09-29"]}}}
        if "earnings-surprise" in url:
            return {"data": {"earningsSurpriseTable": {"rows": [{"dateReported": "9/29/2026", "eps": 1.43,
                                                                 "consensusForecast": "1.36", "percentageSurprise": "5.15"}]}}}
        raise ToolError("no next date")
    monkeypatch.setattr(market, "get_json", fake)
    out = market.earnings_dates({"ticker": "CCL"}, Context(tmp_path))
    assert "saved 1 earnings-release dates" in out
    assert (tmp_path / "data/CCL_earnings.csv").read_text().splitlines()[1] == "2026-09-29,1.43,1.36,5.15"
