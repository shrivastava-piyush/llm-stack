#!/usr/bin/env python3
"""Generate trial tasks deterministically (no randomness); every expected answer is computed from the prompt inputs.

Run: .venv/bin/python -m trials.gen_tasks  -> trials/tasks/gen_*.json
Drafted by the local Qwen3.5-35B; Claude fixed rounding tolerance, a weak long-context question,
restraint tasks without tools, GOOG/GOOGL, and the output path.
"""

import json
import math
import statistics
from datetime import datetime
from pathlib import Path


def fn(name: str, desc: str, props: dict, required: list) -> dict:
    """OpenAI-style tool schema (llama-server rejects bare function schemas)."""
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "properties": props, "required": required}}}


def build_tools() -> list:
    """Build the tool list for tool_tasks."""
    return [
        fn(
            "get_price",
            "Get current price for a ticker",
            {
                "ticker": {"type": "string", "description": "Stock ticker symbol"},
                "currency": {
                    "type": "string",
                    "enum": ["USD", "EUR"],
                    "description": "Currency for the price",
                },
            },
            ["ticker", "currency"],
        ),
        fn(
            "get_history",
            "Get historical prices for a ticker",
            {
                "ticker": {"type": "string", "description": "Stock ticker symbol"},
                "days": {"type": "integer", "description": "Number of days of history"},
            },
            ["ticker", "days"],
        ),
        fn(
            "web_search",
            "Search the web for information",
            {"query": {"type": "string", "description": "Search query"}},
            ["query"],
        ),
        fn(
            "read_file",
            "Read contents of a file",
            {"path": {"type": "string", "description": "File path to read"}},
            ["path"],
        ),
        fn(
            "run_tests",
            "Run test suite for a project",
            {"path": {"type": "string", "description": "Path to test directory"}},
            ["path"],
        ),
        fn(
            "get_fx_rate",
            "Get foreign exchange rate between two currencies",
            {
                "base": {"type": "string", "description": "Base currency code"},
                "quote": {"type": "string", "description": "Quote currency code"},
            },
            ["base", "quote"],
        ),
        fn(
            "send_email",
            "Send an email message",
            {
                "to": {"type": "string", "description": "Recipient email address"},
                "subject": {"type": "string", "description": "Email subject"},
                "body": {"type": "string", "description": "Email body text"},
            },
            ["to", "subject", "body"],
        ),
    ]


def finance_tasks() -> list:
    """Generate 20 finance tasks."""
    tasks = []
    ANS = "Answer briefly. End with the final answer as a plain number."

    # Fixed price lists for percent change
    prices1 = [100, 150, 200, 250, 300]
    prices2 = [120, 180, 240, 310, 380]

    # 5x percent change
    for i in range(5):
        start = prices1[i]
        end = prices2[i]
        pct_change = ((end - start) / start) * 100
        tasks.append({
            "id": f"finance-{i:02d}",
            "profile": "finance",
            "prompt": f"The price of a stock was ${start} and is now ${end}. What is the percent change? (one decimal)",
            "system": ANS,
            "expect": {"answer": {"number": pct_change, "tol": 0.0501}},
        })

    # Fixed principal, rate, years for future value
    principals = [1000, 2000, 3000, 4000, 5000]
    rates = [5, 6, 7, 8, 9]
    years = [1, 2, 3, 4, 5]

    # 5x future value
    for i in range(5):
        p = principals[i]
        r = rates[i] / 100
        n = years[i]
        fv = p * ((1 + r) ** n)
        tasks.append({
            "id": f"finance-{i+5:02d}",
            "profile": "finance",
            "prompt": f"What is the future value of ${p} invested at {rates[i]}% annual interest compounded yearly for {years[i]} years? (to the cent)",
            "system": ANS,
            "expect": {"answer": {"number": fv, "tol": 0.0051}},
        })

    # Fixed start, end, years for CAGR
    start_vals = [1000, 2000, 3000, 4000, 5000]
    end_vals = [1500, 3200, 5100, 6800, 9500]
    cagr_years = [3, 4, 5, 6, 7]

    # 5x CAGR
    for i in range(5):
        start = start_vals[i]
        end = end_vals[i]
        n = cagr_years[i]
        cagr = ((end / start) ** (1 / n) - 1) * 100
        tasks.append({
            "id": f"finance-{i+10:02d}",
            "profile": "finance",
            "prompt": f"An investment grew from ${start} to ${end} over {n} years. What is the CAGR? (one decimal)",
            "system": ANS,
            "expect": {"answer": {"number": cagr, "tol": 0.0501}},
        })

    # Fixed portfolio weights and returns
    weights = [
        ([40, 35, 25], [5, 7, 9]),
        ([30, 50, 20], [6, 8, 10]),
        ([50, 30, 20], [4, 6, 8]),
        ([25, 25, 50], [7, 9, 11]),
        ([60, 25, 15], [5, 7, 9]),
    ]

    # 5x portfolio weighted return
    for i in range(5):
        w = weights[i][0]
        r = weights[i][1]
        weighted_return = sum(w[j] * r[j] for j in range(3)) / 100
        tasks.append({
            "id": f"finance-{i+15:02d}",
            "profile": "finance",
            "prompt": f"A portfolio has 3 holdings with weights {w[0]}%, {w[1]}%, {w[2]}% and returns {r[0]}%, {r[1]}%, {r[2]}%. What is the weighted return? (one decimal)",
            "system": ANS,
            "expect": {"answer": {"number": weighted_return, "tol": 0.0501}},
        })

    return tasks


def data_tasks() -> list:
    """Generate 15 experiment data tasks."""
    tasks = []
    ANS = "Answer briefly. End with the final answer as a plain number."

    # Fixed lists for median (7-9 integers each)
    median_lists = [
        [10, 20, 30, 40, 50, 60, 70],
        [15, 25, 35, 45, 55, 65, 75, 85],
        [5, 15, 25, 35, 45, 55, 65, 75, 85],
        [12, 22, 32, 42, 52, 62, 72],
        [8, 18, 28, 38, 48, 58, 68, 78],
    ]

    # 5x median
    for i in range(5):
        lst = median_lists[i]
        median = statistics.median(lst)
        tasks.append({
            "id": f"data-{i:02d}",
            "profile": "experiment",
            "prompt": f"Find the median of: {lst}",
            "system": ANS,
            "expect": {"answer": {"number": median, "tol": 0.01}},
        })

    # Fixed lists for standard deviation
    stdev_lists = [
        [10, 12, 14, 16, 18, 20, 22],
        [5, 10, 15, 20, 25, 30, 35, 40],
        [100, 105, 110, 115, 120, 125, 130, 135, 140],
        [20, 25, 30, 35, 40, 45, 50, 55],
        [15, 20, 25, 30, 35, 40, 45, 50, 55],
    ]

    # 5x sample standard deviation
    for i in range(5):
        lst = stdev_lists[i]
        stdev = statistics.stdev(lst)
        tasks.append({
            "id": f"data-{i+5:02d}",
            "profile": "experiment",
            "prompt": f"Calculate the sample standard deviation of: {lst} (2 decimals)",
            "system": ANS,
            "expect": {"answer": {"number": stdev, "tol": 0.0051}},
        })

    # Fixed A/B test data
    ab_data = [
        (100, 15, 100, 20),  # (control_users, control_conv, variant_users, variant_conv)
        (200, 25, 200, 35),
        (150, 18, 150, 27),
        (300, 45, 300, 60),
        (250, 30, 250, 42),
    ]

    # 5x A/B test conversion difference
    for i in range(5):
        cu, cc, vu, vc = ab_data[i]
        ctrl_rate = (cc / cu) * 100
        var_rate = (vc / vu) * 100
        diff = var_rate - ctrl_rate
        tasks.append({
            "id": f"data-{i+10:02d}",
            "profile": "experiment",
            "prompt": f"Control: {cc}/{cu} conversions. Variant: {vc}/{vu} conversions. What is the conversion difference in percentage points? (2 decimals)",
            "system": ANS,
            "expect": {"answer": {"number": diff, "tol": 0.0051}},
        })

    return tasks


def long_context_tasks() -> list:
    """Generate 10 long context research tasks with server logs."""
    tasks = []
    ANS = "Answer briefly. End with the final answer as a plain number."

    for i in range(10):
        n_lines = 400 * (i + 1)  # 400, 800, ..., 4000

        # Build deterministic log
        log_lines = []

        for j in range(n_lines):
            node_num = (j * 7 + i) % 23
            is_error = (j % 97) == ((i * 13) % 97)
            level = "ERROR" if is_error else "INFO"
            latency = (j * 31 + i) % 200

            log_lines.append(
                f"2026-03-01T00:00:00 node-{node_num:02d} {level} request served in {latency} ms"
            )


        # Find first ERROR node
        error_count = sum(1 for line in log_lines if " ERROR " in line)
        log_text = "\n".join(log_lines)

        tasks.append({
            "id": f"research-{i:02d}",
            "profile": "research",
            "prompt": f"Analyze the following server log:\n\n<log>\n{log_text}\n</log>\n\nHow many ERROR lines are there in total?",
            "system": ANS,
            "expect": {"answer": {"number": error_count, "tol": 0.01}},
        })

    return tasks


def format_tasks() -> list:
    """Generate 10 format instruction tasks."""
    tasks = []

    # 5x uppercase word tasks
    words = ["hello", "world", "python", "code", "test"]
    for i in range(5):
        w = words[i]
        tasks.append({
            "id": f"format-{i:02d}",
            "profile": "general",
            "prompt": f"Reply with only the word {w} in uppercase.",
            # the scorer is case-insensitive, so this checks "only the word", not the uppercase
            "expect": {"answer": {"regex": rf"^\s*{w.upper()}\.?\s*$"}},
        })

    # 5x comma-separated items tasks
    categories = [
        ("colors", ["red", "blue", "green", "yellow", "purple"]),
        ("fruits", ["apple", "banana", "orange", "mango", "grape"]),
        ("planets", ["mercury", "venus", "earth", "mars", "jupiter"]),
        ("metals", ["iron", "copper", "gold", "silver", "zinc"]),
        ("animals", ["lion", "tiger", "bear", "wolf", "fox"]),
    ]

    for i in range(5):
        cat, items = categories[i]
        # Pick 3 items deterministically
        selected = items[:3]
        tasks.append({
            "id": f"format-{i+5:02d}",
            "profile": "general",
            "prompt": f"Give exactly three comma-separated {cat} and nothing else.",
            "expect": {"answer": {"regex": r"^\s*[A-Za-z]+\s*,\s*[A-Za-z]+\s*,\s*[A-Za-z]+\s*\.?\s*$"}},
        })

    return tasks


def tool_tasks() -> list:
    """Generate 15 tool-based tasks."""
    tasks = []
    ANS = "Answer briefly. End with the final answer as a plain number."
    tools = build_tools()

    # 5x get_fx_rate questions
    fx_pairs = [
        ("EUR", "USD"),
        ("GBP", "USD"),
        ("USD", "JPY"),
        ("EUR", "GBP"),
        ("USD", "CAD"),
    ]

    for i in range(5):
        base, quote = fx_pairs[i]
        tasks.append({
            "id": f"tool-{i:02d}",
            "profile": "finance",
            "prompt": f"What is the {base}/{quote} exchange rate?",
            "tools": tools,
            "expect": {
                "tool": "get_fx_rate",
                "args": {"base": base, "quote": quote},
            },
        })

    # 5x get_history questions
    company_tickers = [
        ("Apple", "AAPL"),
        ("Microsoft", "MSFT"),
        ("Google", "GOOGL"),
        ("Amazon", "AMZN"),
        ("Tesla", "TSLA"),
    ]
    days_list = [7, 14, 30, 60, 90]

    for i in range(5):
        company, ticker = company_tickers[i]
        d = days_list[i]
        tasks.append({
            "id": f"tool-{i+5:02d}",
            "profile": "finance",
            "prompt": f"Get {company}'s closing prices for the last {d} days.",
            "tools": tools,
            "expect": {
                "tool": "get_history",
                "args": {"ticker": {"one_of": ["GOOGL", "GOOG"]} if ticker == "GOOGL" else ticker,
                         "days": {"number": d}},
            },
        })

    # 5x restraint (no tool needed)
    restraint_data = [
        (3, 7),
        (12, 5),
        (8, 9),
        (15, 4),
        (6, 11),
    ]

    for i in range(5):
        a, b = restraint_data[i]
        tasks.append({
            "id": f"tool-{i+10:02d}",
            "profile": "general",
            "prompt": f"What is {a} times {b}?",
            "system": ANS,
            "tools": tools,  # restraint: tools are offered but none should be called
            "expect": {"answer": {"number": a * b, "tol": 0.01}},
        })

    return tasks


def main():
    """Write all task files and verify uniqueness."""
    output_dir = Path(__file__).parent / "tasks"
    output_dir.mkdir(parents=True, exist_ok=True)

    generators = [
        ("finance", finance_tasks),
        ("data", data_tasks),
        ("long_context", long_context_tasks),
        ("format", format_tasks),
        ("tool", tool_tasks),
    ]

    all_ids = set()

    for name, gen_func in generators:
        tasks = gen_func()
        filepath = output_dir / f"gen_{name}.json"

        # Check for duplicate IDs within this batch
        for task in tasks:
            if task["id"] in all_ids:
                raise ValueError(f"Duplicate ID found: {task['id']}")
            all_ids.add(task["id"])

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(tasks, f, indent=1)

        print(f"Generated {len(tasks)} tasks to {filepath.name}")

    print(f"\nTotal unique IDs: {len(all_ids)}")


if __name__ == "__main__":
    main()
