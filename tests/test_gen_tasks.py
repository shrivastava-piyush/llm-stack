import re

from trials import gen_tasks
from trials.tasks import Task

GENERATORS = (gen_tasks.finance_tasks, gen_tasks.data_tasks, gen_tasks.long_context_tasks,
              gen_tasks.format_tasks, gen_tasks.tool_tasks)


def test_deterministic_valid_and_unique():
    first = [t for g in GENERATORS for t in g()]
    assert first == [t for g in GENERATORS for t in g()]  # no randomness
    assert len(first) == 70 and len({t["id"] for t in first}) == 70
    for t in first:
        Task.from_dict(t)


def test_long_context_answers_recount_from_prompt():
    """Independent check: count ERROR lines in the prompt's own log text."""
    for t in gen_tasks.long_context_tasks():
        log = re.search(r"<log>\n(.*)\n</log>", t["prompt"], re.S).group(1)
        assert t["expect"]["answer"]["number"] == sum(" ERROR " in line for line in log.splitlines())
        assert t["expect"]["answer"]["number"] >= 4


def test_restraint_tasks_offer_tools():
    restraint = [t for t in gen_tasks.tool_tasks() if "answer" in t["expect"]]
    assert len(restraint) == 5 and all(t["tools"] for t in restraint)


def test_rounded_answers_accept_either_rounding():
    """Expected values are exact; tol is half a rounding step, so 1-decimal answers pass either way."""
    for t in gen_tasks.finance_tasks():
        m = t["expect"]["answer"]
        if "one decimal" in t["prompt"]:
            assert abs(round(m["number"], 1) - m["number"]) <= m["tol"]
