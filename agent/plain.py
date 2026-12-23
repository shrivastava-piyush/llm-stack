"""Plain-words hook: a local model's chat answer that reads as hard is rewritten in simple words before the owner
sees it (owner, 2026-12-23: "the GPU should respond in simple words when sharing a complex idea"; enforced in code,
not left to the prompt).

`hard(text)` measures the prose (code blocks, links and numbers are left out): long sentences or many long words.
`simplify(...)` asks the same model for one rewrite. Code blocks are swapped for placeholders, so they come back
byte for byte; the rewrite is dropped (the original kept) if a placeholder is lost, it is not plainer, it adds a number, or `keep`
rejects it (worker.py: numbers must still pass the verification gate).
"""
from __future__ import annotations

import re
import sqlite3
from collections.abc import Callable

from agent import audit
from agent.backends import Backend, BackendError
from agent.verify import traced

MAX_SENTENCE_WORDS = 20   # average words per sentence above this reads as hard (plain-English guides: 15-20)
MAX_LONG_WORDS = 0.15     # share of words with 3+ syllables above this reads as hard
MIN_WORDS = 40            # shorter answers are left alone
FENCE = re.compile(r"```.*?```|`[^`\n]+`", re.S)
PLACEHOLDER = re.compile(r"\[\[CODE\d+\]\]")
LINK = re.compile(r"\]\([^)]*\)|https?://\S+")
WORD = re.compile(r"[A-Za-z][A-Za-z'-]*")
SENTENCE_END = re.compile(r"[.!?:]+(?:\s|$)|\n+")
COMMON_LONG = {"every", "everything", "everyone", "anything", "something", "another", "family", "usually",
               "really", "probably", "different", "important", "example", "company", "already", "because",
               "however", "remember", "understand", "together", "actually", "computer", "video", "area"}
SYSTEM = ("Rewrite the answer below in plain, simple words for someone who is smart but not an expert. Keep every "
          "fact, number, name, link and placeholder like [[CODE1]] exactly as it is, and keep the Markdown layout "
          "(bold first line, sections, bullets). Use short sentences (under 15 words) and everyday words. When a "
          "technical term is needed, keep it and explain it in a few simple words the first time. An everyday "
          "comparison helps for a hard idea. Do not add new facts or advice, and do not drop any. Reply with the "
          "rewritten answer only.")


def syllables(word: str) -> int:
    w = word.lower().strip("'-")
    groups = len(re.findall(r"[aeiouy]+", w))
    if w.endswith("e") and not w.endswith(("le", "ee")) and groups > 1:
        groups -= 1
    return max(1, groups)


def prose(text: str) -> str:
    return LINK.sub(" ", PLACEHOLDER.sub(" ", FENCE.sub(" ", text)))


def measure(text: str) -> tuple[int, float, float]:
    """(words, average words per sentence, share of long words) of the prose."""
    body = prose(text)
    words = WORD.findall(body)
    sentences = [s for s in SENTENCE_END.split(body) if WORD.search(s)]
    if not words:
        return 0, 0.0, 0.0
    long = sum(1 for w in words if syllables(w) >= 3 and w.lower() not in COMMON_LONG and not w.isupper())
    return len(words), len(words) / max(1, len(sentences)), long / len(words)


def score(text: str) -> float:
    """How hard the prose reads: above 1 is hard (the worse of the two measures, against its limit)."""
    _, per_sentence, long = measure(text)
    return max(per_sentence / MAX_SENTENCE_WORDS, long / MAX_LONG_WORDS)


def hard(text: str) -> bool:
    return measure(text)[0] >= MIN_WORDS and score(text) > 1


def new_numbers(original: str, rewrite: str) -> list[str]:
    """Figures in the rewrite that the original does not have (the model added a fact)."""
    pool = [v for _, v, _ in numbers_all(original)]
    return [raw for raw, v, d in numbers_all(rewrite) if not traced(v, d, pool)]


def simplify(text: str, backend: Backend, audit_con: sqlite3.Connection | None = None, caller: str = "plain",
             keep: Callable[[str], bool] = lambda t: True) -> str:
    """The answer in plain words, or unchanged when it is already plain or the rewrite is not safe."""
    if not hard(text):
        return text
    codes = FENCE.findall(text)
    masked = text
    for i, c in enumerate(codes, 1):
        masked = masked.replace(c, f"[[CODE{i}]]", 1)
    try:
        r = audit.audited_chat(audit_con, caller, backend, [{"role": "system", "content": SYSTEM},
                                                             {"role": "user", "content": masked}],
                               max_tokens=4096, temperature=0.2)
    except BackendError:
        return text
    out = r.text.strip()
    if r.empty or not out or any(out.count(f"[[CODE{i}]]") != 1 for i in range(1, len(codes) + 1)):
        return text
    for i, c in enumerate(codes, 1):
        out = out.replace(f"[[CODE{i}]]", c)
    if measure(out)[0] < measure(text)[0] * 0.4 or score(out) >= score(text) or new_numbers(text, out) \
            or not keep(out):
        return text
    return out


def numbers_all(text: str) -> list[tuple[str, float, int]]:
    """Every figure in the prose, with its decimals (dates and years count too: they are facts)."""
    out = []
    for m in re.finditer(r"(?<![\w.])\d[\d,]*(?:\.\d+)?", prose(text)):
        clean = m.group(0).replace(",", "")
        try:
            out.append((m.group(0), float(clean), len(clean.split(".")[1]) if "." in clean else 0))
        except ValueError:
            continue
    return out
