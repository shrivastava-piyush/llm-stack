import pytest

from trials.routing_ab import TASKS, Outcome, final_number, grade, report

T = {t.id: t for t in TASKS}


def test_hand_values():
    assert T["h-fifo"].answer == pytest.approx(2718.75)
    assert T["h-bayes"].answer == pytest.approx(100 * 0.004802 / (0.004802 + 0.995 * 0.0025))
    assert T["h-doors"].answer == 75.0 and T["s-days"].answer == 293 and T["h-schedule"].answer == 6
    assert T["h-fee"].answer == pytest.approx(100 * ((1.34 * (1 - 0.00125) ** 24) ** 0.5 - 1))
    assert [sum(t.label == lab for t in TASKS) for lab in ("simple", "hard", "complex")] == [8, 8, 5]


def test_final_number_and_grade():
    assert final_number("so the answer is\nFINAL: $2,718.75") == 2718.75
    assert final_number("FINAL: **14.03**") == 14.03
    assert final_number("about 75% chance") == 75.0 and final_number("no numbers") is None
    assert grade(T["h-fifo"], "FINAL: 2718.75") and not grade(T["h-fifo"], "FINAL: 2728.75")
    assert grade(T["s-capital"], "It's Canberra.") and not grade(T["s-capital"], "Sydney")
    assert grade(T["s-gputemp"], "The GPU is at 47 °C.") and grade(T["s-gputemp"], "47°C")


def test_report_counts():
    def o(task, label, arm, correct, handed=False):
        return Outcome(task, label, arm, True, correct, handed, 10.0, "")
    outs = [o("a", "simple", "gpu_only", True), o("b", "hard", "gpu_only", False),
            o("a", "simple", "gpu_routes", True), o("b", "hard", "gpu_routes", True, handed=True)]
    text = report(outs, [(1000, 100)])
    assert "| gpu_only | 1/2 | 1/1 | 0/1 |" in text and "| gpu_routes | 2/2 | 1/1 | 1/1 |" in text
    assert "only gpu_only right 0, only gpu_routes right 1, exact McNemar p = 1.000" in text
    assert "GPU hand-offs: simple 0/1, hard 1/1" in text and "Claude calls: 1, tokens 1000 in / 100 out" in text
