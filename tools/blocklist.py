"""Safe links: every URL the web tools open is checked first, locally (no URL is sent to a lookup service).

Refused: hosts on public malware/phishing blocklists (and their subdomains), raw IP addresses instead of a
name, and ports other than 80/443. The lists are downloaded to ~/llm-data/blocklists and refreshed when
older than REFRESH_S; if they have never been downloaded, links are refused (fail closed).
"""
from __future__ import annotations

import ipaddress
import os
import time
import urllib.parse
from pathlib import Path

from tools.base import ToolError

DIR = Path(os.environ.get("LLM_BLOCKLIST_DIR", Path.home() / "llm-data/blocklists"))
REFRESH_S = 24 * 3600  # estimate: the feeds update several times a day
# (name, url, format): hosts = "0.0.0.0 host" lines, domains = one per line, urls = full URLs
LISTS = [
    ("urlhaus-malware", "https://malware-filter.gitlab.io/malware-filter/urlhaus-filter-hosts.txt", "hosts"),
    ("phishing-filter", "https://malware-filter.gitlab.io/malware-filter/phishing-filter-hosts.txt", "hosts"),
    ("phishing-army", "https://phishing.army/download/phishing_army_blocklist.txt", "domains"),
    ("openphish", "https://raw.githubusercontent.com/openphish/public_feed/refs/heads/main/feed.txt", "urls"),
]
_cache: dict[str, str] = {}   # host -> list name
_loaded_at = 0.0


def parse(text: str, fmt: str) -> set[str]:
    hosts = set()
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip().lower()
        if not line:
            continue
        if fmt == "hosts":
            parts = line.split()
            host = parts[1] if len(parts) >= 2 else ""
        elif fmt == "urls":
            host = urllib.parse.urlsplit(line).hostname or ""
        else:
            host = line
        if host and host not in ("0.0.0.0", "localhost"):
            hosts.add(host.rstrip("."))
    return hosts


def refresh(now: float | None = None) -> int:
    """Download lists older than REFRESH_S; a failed download keeps the old copy. Returns lists updated."""
    from tools.web import get  # the downloads themselves go through the safe fetcher
    now = time.time() if now is None else now
    DIR.mkdir(parents=True, exist_ok=True)
    updated = 0
    for name, url, _ in LISTS:
        path = DIR / f"{name}.txt"
        if path.exists() and now - path.stat().st_mtime < REFRESH_S:
            continue
        try:
            _, _, body = get(url, limit=50 * 2**20, truncate=False, check=False)
        except ToolError:
            continue
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(body)
        tmp.replace(path)
        updated += 1
    return updated


def load() -> dict[str, str]:
    global _cache, _loaded_at
    newest = max((p.stat().st_mtime for p in DIR.glob("*.txt")), default=0.0)
    if newest > _loaded_at:
        cache = {}
        for name, _, fmt in LISTS:
            path = DIR / f"{name}.txt"
            if path.exists():
                for host in parse(path.read_text(errors="replace"), fmt):
                    cache.setdefault(host, name)
        _cache, _loaded_at = cache, newest
    return _cache


def check(url: str) -> None:
    """ToolError if the link is not safe to open."""
    u = urllib.parse.urlsplit(url)
    host = (u.hostname or "").lower().rstrip(".")
    try:
        ipaddress.ip_address(host)
        raise ToolError("links to raw IP addresses are not opened (common for malware); use a named site")
    except ValueError:
        pass
    if u.port not in (None, 80, 443):
        raise ToolError(f"links on unusual ports ({u.port}) are not opened")
    try:
        refresh()
    except OSError:
        pass  # keep using the copies we have
    hosts = load()
    if not hosts:
        raise ToolError("link safety lists are not available yet, so no links are opened")
    parts = host.split(".")
    for i in range(len(parts) - 1):  # the host and each parent domain (a.b.evil.com -> evil.com)
        if (listed := hosts.get(".".join(parts[i:]))) is not None:
            raise ToolError(f"not opened: {host} is on the {listed} list of malware/phishing sites")
