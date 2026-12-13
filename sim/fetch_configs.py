"""Re-download each model's config.json and check sim/models.py against it.

Usage: python -m sim.fetch_configs [--cache DIR]
Downloads only config.json (a few KB each), never weights. Exit code 1 if any
value in sim.models.CONFIGS differs from the official file.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

from sim.models import CONFIGS, config_url, layer_types


def compare(stored: dict, official: dict) -> list[str]:
    """Return a list of mismatches between stored values and an official config."""
    text = official.get("text_config", official)
    problems = []
    for name, want in stored.items():
        if name == "layer_pattern":
            got = layer_types(want, text["num_hidden_layers"])
            if text.get("layer_types") != got:
                problems.append("layer_types differs from layer_pattern")
            continue
        if name == "tie_word_embeddings":
            have = text.get(name, official.get(name))
        else:
            have = text.get(name)
        if have != want:
            problems.append(f"{name}: stored {want!r}, official {have!r}")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", type=Path, default=Path.home() / "llm-data/sim/configs")
    args = ap.parse_args(argv)
    args.cache.mkdir(parents=True, exist_ok=True)
    bad = 0
    for key in CONFIGS:
        url = config_url(key)
        with urllib.request.urlopen(url, timeout=30) as r:
            raw = r.read()
        (args.cache / f"{key}.json").write_bytes(raw)
        problems = compare(CONFIGS[key]["config"], json.loads(raw))
        print(f"{'OK ' if not problems else 'BAD'} {key:18s} {url}")
        for p in problems:
            print(f"    {p}")
        bad += bool(problems)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
