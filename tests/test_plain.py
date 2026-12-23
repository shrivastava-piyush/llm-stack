from agent import plain
from agent.backends import Backend, BackendError, Reply

HARD = ("**Attention** Self-attention mechanisms computationally evaluate contextual relationships between every "
        "position simultaneously, allowing transformer architectures to dynamically prioritize informative "
        "historical interactions, whereas recurrent architectures sequentially propagate representations, "
        "progressively attenuating information originating from considerably earlier positions.\n\n"
        "```python\nscores = q @ k.T / d ** 0.5\n```\nAccuracy improved to **71.3%** on held-out sequences.")
EASY = ("**It looks back at your recent apps.** The model checks which earlier apps matter most. Then it guesses "
        "the next one. Think of a friend who knows you open maps after the calendar. It gets about 71.3% right. "
        "That is good for a small model. It runs on the phone, so your data stays with you all the time.")


class Fake:
    def __init__(self, text):
        self.text, self.seen = text, []

    def __call__(self, con, caller, backend, messages, **kw):
        self.seen.append(messages[1]["content"])
        if isinstance(self.text, Exception):
            raise self.text
        return Reply(self.text(messages[1]["content"]) if callable(self.text) else self.text, "m", 1, 1, 0, 0.1, 1.0)


GPU = Backend("gpu", "http://x")


def test_measures_prose_only():
    assert plain.hard(HARD) and not plain.hard(EASY)
    assert not plain.hard("Computational " * 10)  # too short to judge
    assert plain.measure("```\n" + "internationalization " * 50 + "\n```")[0] == 0


def test_a_hard_answer_is_rewritten_and_code_comes_back_exactly(monkeypatch):
    fake = Fake(EASY + "\n\n[[CODE1]]")
    monkeypatch.setattr(plain.audit, "audited_chat", fake)
    out = plain.simplify(HARD, GPU)
    assert out.startswith("**It looks back") and "scores = q @ k.T / d ** 0.5" in out
    assert "[[CODE1]]" in fake.seen[0] and "scores" not in fake.seen[0]


def test_unsafe_rewrites_keep_the_original(monkeypatch):
    for bad in (EASY, HARD.replace("```python\nscores = q @ k.T / d ** 0.5\n```", "[[CODE1]]"),
                "short", BackendError("down")):
        monkeypatch.setattr(plain.audit, "audited_chat", Fake(bad))
        assert plain.simplify(HARD, GPU) == HARD, bad  # lost code, still hard, cut short, model down
    monkeypatch.setattr(plain.audit, "audited_chat", Fake(EASY + "\n[[CODE1]]"))
    assert plain.simplify(HARD, GPU, keep=lambda t: False) == HARD  # e.g. numbers no longer verified
    monkeypatch.setattr(plain.audit, "audited_chat", Fake(EASY + " Use 4-8 heads.\n[[CODE1]]"))
    assert plain.simplify(HARD, GPU) == HARD  # a figure the original did not have: a new fact
    called = Fake(EASY)
    monkeypatch.setattr(plain.audit, "audited_chat", called)
    assert plain.simplify(EASY, GPU) == EASY and not called.seen  # plain already: no model call
