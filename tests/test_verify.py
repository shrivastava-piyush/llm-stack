import json

from agent import verify


def transcript(path, calls):
    """calls: (tool name, output) pairs -> a saved transcript like agent/loop.py writes."""
    msgs = []
    for i, (name, out) in enumerate(calls):
        msgs.append({"role": "assistant", "tool_calls": [{"id": f"c{i}", "function": {"name": name, "arguments": "{}"}}]})
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": out})
    path.write_text(json.dumps({"messages": msgs}))
    return path


REAL = [("price_history", "saved 2510 trading days of CCL to data/CCL_daily.csv"),
        ("earnings_dates", "saved 62 earnings-release dates of CCL"),
        ("python", "exit 0\nevents 24\nmean_move 0.0352\nwin_rate 58.33\nstd 0.0871")]


def test_computed_answer_passes(tmp_path):
    ev = verify.gather([transcript(tmp_path / "t.json", REAL)])
    answer = "📊 **Over 24 earnings since 2015, CCL moved +3.52% on average** (win rate **58.3%**, std 8.71%)."
    assert verify.check(answer, ev) == []


def test_invented_numbers_fail(tmp_path):
    ev = verify.gather([transcript(tmp_path / "t.json", REAL)])
    problems = verify.check("On-day move averaged +13.4%, beats 100%... +3.52%", ev)
    assert len(problems) == 1 and "13.4%" in problems[0] and "100%" in problems[0]


def test_no_data_or_no_code_fails(tmp_path):
    fabricated = [("web_search", "results ..."), ("python", "exit 1\nModuleNotFoundError: yfinance")]
    problems = verify.check("CCL rose 3.4% on earnings", verify.gather([transcript(tmp_path / "t.json", fabricated)]))
    assert any("no real data" in p for p in problems) and any("no analysis code" in p for p in problems)


def test_refused_data_tool_does_not_count(tmp_path):
    ev = verify.gather([transcript(tmp_path / "t.json", [("download_url", "not saved: binary"), ("python", "exit 0\n1")])])
    assert ev.data_tools == [] and ev.python_ok == 1


def test_dates_years_and_small_counts_are_not_checked():
    assert verify.numbers("On 12/18 in 2026, 4 quarters, step 3") == []
    assert [n[0] for n in verify.numbers("down $1,234.50 or 12.5%")] == ["$1,234.50", "12.5%"]


def test_analysis_detection_uses_the_owners_latest_message():
    assert verify.is_analysis("Recent conversation:\nOwner: hi\nAssistant: x\n\nOwner: Real backtrst")
    assert not verify.is_analysis("Recent conversation:\nOwner: do a backtest\nAssistant: x\n\nOwner: thanks")


def test_numbers_inside_links_are_not_claims():
    text = "Options imply 5.2% ([source](https://investing.com/news/x-93CH-5082331)) see https://ig.com/n-261204"
    assert [n[0] for n in verify.numbers(text)] == ["5.2%"]
