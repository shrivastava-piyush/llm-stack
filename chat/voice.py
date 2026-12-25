"""Spoken replies: answers over MAX_TEXT_WORDS go out as a voice message instead of text (owner, 2026-12-18).

The reply is turned into plain sentences by fixed rules (no model, so no fact can change) and read by Kokoro
(open model, on this PC's CPU) in a separate process, so its memory is freed after each message. Whatever cannot
be spoken (engine missing, failure, a script the voice cannot read) goes out as text.
Run by hand: echo "Hello" | .venv/bin/python -m chat.voice out.ogg
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

MAX_TEXT_WORDS = 30  # the owner's limit: longer answers are spoken
MODELS = Path(os.environ.get("LLM_VOICE_DIR", Path.home() / "llm-data/models/voice"))
MODEL, VOICES = "kokoro-v1.0.onnx", "voices-v1.0.bin"
VOICE, LANG = "af_heart", "en-us"
PLAYER = 1.5        # the owner's Element player stays at 1.5x (owner, 2026-12-25: "still 1.5")
SPEED = 1.25 / PLAYER  # owner: 1.25x as heard, so the voice is made slower to match the player
TIMEOUT_S = 600.0    # measured: about 5 s per 1,000 characters
OPUS_RATE = "24k"
REPO = Path(__file__).resolve().parents[1]

AS_TEXT = re.compile(r"\b(?:(?:in|as|by|via) (?:a )?(?:text|writing)\b(?! (?:file|document|format))|text (?:only|please|reply|"
                     r"version|response)|(?:no|not|without) (?:a )?voice|write it (?:out|down)|full text|"
                     r"(?:send|give|show)(?: me)?(?: it| that| this)?(?: the)? text)\b", re.I)
FENCE = re.compile(r"^(```|~~~).*?^\1[^\n]*$", re.S | re.M)
RULE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)*\|?\s*$")
EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2190-\u21FF\u2300-\u23FF\u2600-\u27BF\u2B00-\u2BFF\uFE0F\u200D\u20E3]")
SAY = [(re.compile(p), r) for p, r in (
    (r"\s*(?:→|⇒|->)\s*", " to "), (r"[≈~](?=\s?[$\d])", "about "), (r"(?<=\d)\s*[–—-]\s*(?=[$\d])", " to "),
    (r"(?<=\w)\+(?=[\s.,;:)]|$)", " or more"),
    (r"(?<!\w)[−-](?=\$?\d)", "minus "), (r"(?<!\w)\+(?=\$?\d)", "plus "), (r"≥", " at least "), (r"≤", " at most "), (r"×", " times "),
    (r"\s*°\s*C\b", " degrees Celsius"), (r"\s*°\s*F\b", " degrees Fahrenheit"), (r"°", " degrees"),
    (r"\s*·\s*", ", "), (r"(?<=\w)\s+/\s+(?=\w)", " or "), (r"&", " and "))]


def table_row(line: str, header: list[str] | None) -> str:
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    if header and len(header) == len(cells) > 1:
        return f"{cells[0]}: " + ", ".join(f"{h} {c}" if h else c for h, c in zip(header[1:], cells[1:]))
    return ", ".join(c for c in cells if c)


def spoken(markdown: str) -> str:
    """The reply as plain sentences: no Markdown, emoji, links or code; tables read row by row."""
    text = FENCE.sub("\nThere is a code block here. Type text to read it.\n", markdown)
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"<?https?://(?:www\.)?([^/\s)>]+)[^\s)>]*>?", r"\1", text)
    lines, out, header = text.splitlines(), [], None
    for i, line in enumerate(lines):
        if RULE.match(line) and "-" in line:
            continue
        if line.count("|") >= 2:
            if i + 1 < len(lines) and RULE.match(lines[i + 1]):
                header = [c.strip() for c in line.strip().strip("|").split("|")]
                continue
            line = table_row(line, header)
        else:
            header = None
        line = re.sub(r"^\s*(?:#{1,6}\s+|>\s?|[-*+•]\s+(?:\[[ xX]\]\s+)?)", "", line)
        line = re.sub(r"^\s*(\d+)[.)]\s+", r"\1: ", line)
        line = re.sub(r"(\*\*|__|~~|`)", "", line)
        line = re.sub(r"(?<!\w)[*_](\S(?:[^*_]*\S)?)[*_](?!\w)", r"\1", line)
        for pattern, word in SAY:
            line = pattern.sub(word, line)
        line = " ".join(EMOJI.sub(" ", line).split())
        if line and re.search(r"\w", line):
            out.append(line if line[-1] in ".!?:;," else line + ".")
    return "\n".join(out)


def readable(text: str) -> bool:
    """The English voice cannot read other scripts (Hindi, Chinese, ...)."""
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and sum(ord(c) < 0x250 for c in letters) >= 0.9 * len(letters)


def wanted(answer: str, question: str) -> bool:
    """Should this answer be spoken? Not if it is short or the owner asked for text."""
    say = spoken(answer)
    return len(say.split()) > MAX_TEXT_WORDS and readable(say) and not AS_TEXT.search(question)


def make(answer: str, out: Path) -> bool:
    """Write the spoken answer as Ogg/Opus; False if that did not work. Blocks: run it in a thread."""
    if not all((MODELS / f).is_file() for f in (MODEL, VOICES)):
        return False
    try:
        subprocess.run(["nice", "-n", "10", sys.executable, "-m", "chat.voice", str(out)], input=spoken(answer),
                       text=True, capture_output=True, timeout=TIMEOUT_S, check=True, cwd=REPO)
    except subprocess.CalledProcessError as e:
        print(f"voice failed: {e.stderr[-500:]}", file=sys.stderr)
        return False
    except (OSError, subprocess.SubprocessError) as e:
        print(f"voice failed: {type(e).__name__}", file=sys.stderr)
        return False
    return out.is_file() and out.stat().st_size > 0


def main() -> None:
    from kokoro_onnx import Kokoro  # only here: the bot itself never loads the model
    samples, rate = Kokoro(str(MODELS / MODEL), str(MODELS / VOICES)).create(sys.stdin.read(), voice=VOICE,
                                                                                       speed=SPEED, lang=LANG)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(rate), "-ac", "1", "-i", "-",
                    "-c:a", "libopus", "-b:a", OPUS_RATE, "-application", "voip", sys.argv[1]],
                   input=samples.astype("float32").tobytes(), check=True)


if __name__ == "__main__":
    main()
