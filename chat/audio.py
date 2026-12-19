"""Audio for Matrix messages: length, waveform and the fields that make Element show a player.

Ogg/Opus is what Element records itself, so those files are marked as voice messages (MSC3245); other audio
is a normal audio message. If ffmpeg cannot read a file, it is sent as a plain file instead.
"""
from __future__ import annotations

import array
import subprocess
import sys
from pathlib import Path

RATE = 8000        # Hz for measuring: enough for length and loudness
BARS = 100         # waveform points
BAR_MAX = 1024     # loudest point (MSC3246 range)
TIMEOUT_S = 60.0


def samples(path: Path) -> array.array:
    """Mono 16-bit samples; empty if the file cannot be read as audio."""
    out = array.array("h")
    try:
        p = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-vn", "-ac", "1", "-ar", str(RATE),
                            "-f", "s16le", "-"], capture_output=True, timeout=TIMEOUT_S, check=True)
    except (OSError, subprocess.SubprocessError):
        return out
    out.frombytes(p.stdout[:len(p.stdout) // 2 * 2])
    if sys.byteorder == "big":
        out.byteswap()
    return out


def waveform(pcm: array.array, bars: int = BARS) -> list[int]:
    """Peak loudness per slice, scaled so the loudest is BAR_MAX."""
    n = min(bars, len(pcm))
    peaks = [max(map(abs, pcm[i * len(pcm) // n:(i + 1) * len(pcm) // n])) for i in range(n)]
    top = max(peaks, default=0) or 1
    return [p * BAR_MAX // top for p in peaks]


def is_opus(path: Path) -> bool:
    with path.open("rb") as f:
        head = f.read(64)
    return head.startswith(b"OggS") and b"OpusHead" in head


def fields(path: Path) -> dict | None:
    """Message fields for an audio file ({"msgtype", "info", ...}); None if it is not playable audio."""
    pcm = samples(path)
    if not pcm:
        return None
    ms = len(pcm) * 1000 // RATE
    out = {"msgtype": "m.audio", "info": {"duration": ms},
           "org.matrix.msc1767.audio": {"duration": ms, "waveform": waveform(pcm)}}
    if is_opus(path):
        out["org.matrix.msc3245.voice"] = {}
    return out
