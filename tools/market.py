"""Real market data saved as CSV files in the workspace, so analyses (backtests) run on real numbers.

price_history: daily open/high/low/close/volume from Nasdaq's public quote API (about 10 years back;
prices as Nasdaq provides them, not adjusted for dividends).
earnings_dates: official earnings-release dates from SEC EDGAR (8-K filings with Item 2.02, about 2012 on),
plus EPS, consensus and surprise for the last 4 quarters and the next expected date from Nasdaq.
Both go through the safe fetcher (tools/web.py: public sites only, safe-link checks, web taint).
"""
from __future__ import annotations

import csv
import datetime as dt
import io
import json
import re

from tools.base import Context, Tool, ToolError
from tools.files import resolve
from tools.web import WEB, get

NASDAQ = "https://api.nasdaq.com/api"
SEC_SEARCH = "https://efts.sec.gov/LATEST/search-index?keysTyped="
SEC_SUBMISSIONS = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
TICKER = re.compile(r"^[A-Z][A-Z0-9.\-]{0,9}$")


def ticker_arg(args: dict) -> str:
    t = str(args.get("ticker") or "").strip().upper()
    if not TICKER.match(t):
        raise ToolError("ticker must be a stock symbol like CCL or BRK.B")
    return t


def date_arg(args: dict, key: str, default: dt.date) -> dt.date:
    raw = args.get(key)
    if raw in (None, ""):
        return default
    try:
        return dt.date.fromisoformat(str(raw))
    except ValueError:
        raise ToolError(f"{key} must be a date like 2020-01-31") from None


def number(text: str) -> float:
    return float(str(text).replace("$", "").replace(",", "").strip() or "nan")


def get_json(url: str) -> dict:
    _, _, body = get(url, accept="application/json")
    try:
        return json.loads(body)
    except ValueError:
        raise ToolError(f"not JSON from {url.split('/')[2]}") from None


def price_rows(data: dict) -> list[dict]:
    rows = ((data.get("data") or {}).get("tradesTable") or {}).get("rows") or []
    out = []
    for r in rows:
        try:
            d = dt.datetime.strptime(r["date"], "%m/%d/%Y").date()
            out.append({"date": d.isoformat(), "open": number(r["open"]), "high": number(r["high"]),
                        "low": number(r["low"]), "close": number(r["close"]),
                        "volume": int(number(r["volume"]))})
        except (KeyError, ValueError):
            continue
    return sorted(out, key=lambda x: x["date"])


def write_csv(ctx: Context, name: str, rows: list[dict]) -> None:
    path = resolve(ctx, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    path.write_text(buf.getvalue())


def price_history(args: dict, ctx: Context) -> str:
    t = ticker_arg(args)
    end = date_arg(args, "end", dt.date.today())
    start = date_arg(args, "start", end - dt.timedelta(days=3650))
    if start > end:
        raise ToolError("start is after end")
    ctx.flags.add(WEB)
    rows: list[dict] = []
    for asset in ("stocks", "etf"):
        for shift in (0, -1, 1, -2):  # Nasdaq refuses some start dates ("Something went wrong"); a day off works
            rows = price_rows(get_json(f"{NASDAQ}/quote/{t}/historical?assetclass={asset}"
                                       f"&fromdate={start + dt.timedelta(days=shift)}&todate={end}&limit=9999"))
            if rows:
                break
        if rows:
            break
    rows = [r for r in rows if start.isoformat() <= r["date"] <= end.isoformat()]
    if not rows:
        raise ToolError(f"no price data for {t} (check the symbol; stocks and ETFs are supported)")
    name = str(args.get("save_as") or f"data/{t}_daily.csv")
    write_csv(ctx, name, rows)
    return (f"saved {len(rows)} trading days of {t} to {name} ({rows[0]['date']} to {rows[-1]['date']}; columns "
            f"date, open, high, low, close, volume; not adjusted for dividends). Last close {rows[-1]['close']}.")


def sec_cik(ticker: str) -> int:
    hits = get_json(SEC_SEARCH + ticker).get("hits", {}).get("hits", [])
    for h in hits:
        if ticker in str(h.get("_source", {}).get("tickers", "")).upper().replace(" ", "").split(","):
            return int(h["_id"])
    raise ToolError(f"{ticker} not found at the SEC (only US-listed companies file there)")


def sec_earnings_dates(submissions: dict) -> list[str]:
    r = submissions.get("filings", {}).get("recent", {})
    return sorted({r["filingDate"][i] for i in range(len(r.get("form", [])))
                   if r["form"][i] == "8-K" and "2.02" in str(r["items"][i]).split(",")})


def earnings_dates(args: dict, ctx: Context) -> str:
    t = ticker_arg(args)
    ctx.flags.add(WEB)
    dates = sec_earnings_dates(get_json(SEC_SUBMISSIONS.format(cik=sec_cik(t))))
    if not dates:
        raise ToolError(f"no earnings filings found for {t}")
    surprise = {}
    try:
        table = get_json(f"{NASDAQ}/company/{t}/earnings-surprise")["data"]["earningsSurpriseTable"]["rows"]
        for r in table:
            d = dt.datetime.strptime(r["dateReported"], "%m/%d/%Y").date().isoformat()
            surprise[d] = (r.get("eps"), r.get("consensusForecast"), r.get("percentageSurprise"))
    except (ToolError, KeyError, TypeError, ValueError):
        pass  # EPS details are a bonus; the SEC dates are the backbone
    rows = [{"date": d, "eps": surprise.get(d, ("", "", ""))[0], "consensus_eps": surprise.get(d, ("", "", ""))[1],
             "surprise_pct": surprise.get(d, ("", "", ""))[2]} for d in dates]
    name = str(args.get("save_as") or f"data/{t}_earnings.csv")
    write_csv(ctx, name, rows)
    upcoming = ""
    try:
        upcoming = " " + get_json(f"{NASDAQ}/analyst/{t}/earnings-date")["data"]["reportText"].split(".")[0].strip()
    except (ToolError, KeyError, TypeError):
        pass
    return (f"saved {len(rows)} earnings-release dates of {t} to {name} ({dates[0]} to {dates[-1]}; SEC 8-K Item "
            f"2.02 filing dates, usually the release day; EPS/consensus/surprise filled for the last "
            f"{sum(1 for d in dates if d in surprise)}).{upcoming}")


MARKET_TOOLS = [
    Tool("price_history", "Real daily prices for a stock or ETF saved as CSV in the workspace (date, open, high, "
         "low, close, volume; about 10 years back). Use it for any backtest or price analysis, then load the file "
         "with the python tool.",
         {"type": "object", "properties": {
             "ticker": {"type": "string"}, "start": {"type": "string", "description": "YYYY-MM-DD"},
             "end": {"type": "string", "description": "YYYY-MM-DD (default today)"},
             "save_as": {"type": "string", "description": "default data/<TICKER>_daily.csv"}},
          "required": ["ticker"]}, price_history),
    Tool("earnings_dates", "Real earnings-release dates of a US-listed company (SEC filings, about 2012 on) "
         "saved as CSV, with EPS, consensus and surprise for the last 4 quarters, plus the next expected date.",
         {"type": "object", "properties": {
             "ticker": {"type": "string"},
             "save_as": {"type": "string", "description": "default data/<TICKER>_earnings.csv"}},
          "required": ["ticker"]}, earnings_dates),
]
