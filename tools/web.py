"""Read-only internet for the local agent: web_search and fetch_url.

Safety rules (deterministic):
- GET only, http(s) only, no cookies or credentials; nothing is posted or uploaded.
- Public internet only: every hop (redirects included) must resolve to global IP addresses, and the
  connection goes to the address that was checked (no DNS rebinding), so this PC, the home network
  and the tailnet are unreachable.
- Size and time limits; HTML is reduced to readable text.
- Safe links: every URL (each redirect too) is checked against malware/phishing blocklists kept on this PC;
  raw-IP links and unusual ports are refused (tools/blocklist.py).
- Downloads: only data and document files (CSV, JSON, text, PDF, Excel/Word without macros, images),
  checked by their actual content, not just the name; programs, scripts, archives and macro files are
  refused. Saved without execute permission, and only ever opened inside the sandbox or by the vision model.
- Taint: after a job reads anything from the web, actions that change this PC need the owner's approval
  for the rest of that job (tools/host.py, tools/hostfiles.py check ctx.flags), so a web page cannot
  steer the agent into changing the PC.
"""
from __future__ import annotations

import gzip
import html
import io
import zipfile
import http.client
import ipaddress
import json
import re
import socket
import ssl
import urllib.parse
from html.parser import HTMLParser
from pathlib import Path

from tools import blocklist
from tools.base import Context, Tool, ToolError
from tools.files import resolve

USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64; rv:128.0) Gecko/20100101 Firefox/128.0"
TIMEOUT_S = 20.0
MAX_BYTES = 3 * 2**20      # estimate: enough for article pages and data feeds
MAX_DOWNLOAD_BYTES = 100 * 2**20  # estimate: data files (CSV, Excel, PDF) saved to the workspace
MAX_CHARS = 12000          # text returned per call; use `start` for the rest
MAX_REDIRECTS = 5
SEARCH_URL = "https://html.duckduckgo.com/html/?q="
WEB = "web"                # ctx.flags marker: this job has read web content


def public_ips(host: str, port: int) -> list[str]:
    """The host's addresses if all are public; ToolError otherwise."""
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as e:
        raise ToolError(f"cannot resolve {host}: {e}") from None
    ips = sorted({i[4][0] for i in infos})
    for ip in ips:
        if not ipaddress.ip_address(ip.split("%")[0]).is_global:
            raise ToolError(f"{host} is not on the public internet ({ip}); local addresses are not allowed")
    return ips


class _PinnedHTTPS(http.client.HTTPSConnection):
    """HTTPS to a checked IP, with the real host name for TLS (certificate and SNI)."""

    def __init__(self, host: str, ip: str, port: int):
        super().__init__(host, port, timeout=TIMEOUT_S, context=ssl.create_default_context())
        self._ip = ip

    def connect(self) -> None:
        sock = socket.create_connection((self._ip, self.port), self.timeout)
        self.sock = self._context.wrap_socket(sock, server_hostname=self.host)


class _PinnedHTTP(http.client.HTTPConnection):
    def __init__(self, host: str, ip: str, port: int):
        super().__init__(host, port, timeout=TIMEOUT_S)
        self._ip = ip

    def connect(self) -> None:
        self.sock = socket.create_connection((self._ip, self.port), self.timeout)


def get(url: str, accept: str = "*/*", limit: int = MAX_BYTES, truncate: bool = True,
        check: bool = True) -> tuple[str, str, bytes]:
    """GET a public URL, following redirects safely. Returns (final url, content type, body); a body over
    `limit` is cut (pages) or refused (downloads, truncate=False). Every hop is checked against the safe-link
    rules (tools/blocklist.py) unless check=False (only for downloading those lists themselves)."""
    for _ in range(MAX_REDIRECTS + 1):
        u = urllib.parse.urlsplit(url)
        if u.scheme not in ("http", "https") or not u.hostname:
            raise ToolError(f"only http(s) URLs are allowed: {url[:200]}")
        if u.username or u.password:
            raise ToolError("URLs with credentials are not allowed")
        if check:
            blocklist.check(url)
        port = u.port or (443 if u.scheme == "https" else 80)
        ip = public_ips(u.hostname, port)[0]
        conn = (_PinnedHTTPS if u.scheme == "https" else _PinnedHTTP)(u.hostname, ip, port)
        path = urllib.parse.urlunsplit(("", "", u.path or "/", u.query, ""))
        try:
            conn.request("GET", path, headers={"User-Agent": USER_AGENT, "Accept": accept,
                                               "Accept-Encoding": "gzip", "Accept-Language": "en-US,en;q=0.8"})
            r = conn.getresponse()
            if r.status in (301, 302, 303, 307, 308) and r.getheader("Location"):
                url = urllib.parse.urljoin(url, r.getheader("Location"))
                continue
            body = r.read(limit + 1)
        except (OSError, http.client.HTTPException) as e:
            raise ToolError(f"fetch failed: {e}") from None
        finally:
            conn.close()
        if len(body) > limit:
            if not truncate:
                raise ToolError(f"file larger than {limit // 2**20} MiB")
            body = body[:limit]
        if r.getheader("Content-Encoding") == "gzip":
            try:
                body = gzip.decompress(body)
            except (OSError, EOFError):
                raise ToolError("could not decompress the response") from None
        if r.status >= 400:
            raise ToolError(f"HTTP {r.status} from {u.hostname}")
        return url, (r.getheader("Content-Type") or "").lower(), body
    raise ToolError("too many redirects")


class _Text(HTMLParser):
    """Readable text of an HTML page (scripts, styles and navigation chrome dropped)."""
    SKIP = {"script", "style", "noscript", "svg", "head", "nav", "footer", "form"}
    BLOCK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article", "table"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip += 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.skip:
            self.skip -= 1

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def html_text(page: str) -> str:
    p = _Text()
    p.feed(page)
    lines = (re.sub(r"[ \t\r\f\v]+", " ", line).strip() for line in "".join(p.parts).splitlines())
    return "\n".join(line for line in lines if line)


def decode(ctype: str, body: bytes) -> str:
    m = re.search(r"charset=([\w-]+)", ctype)
    try:
        return body.decode(m.group(1) if m else "utf-8", errors="replace")
    except LookupError:
        return body.decode("utf-8", errors="replace")


def fetch_url(args: dict, ctx: Context) -> str:
    url, start = args.get("url"), args.get("start") or 0
    if not isinstance(url, str) or not url.strip():
        raise ToolError("url must be a non-empty string")
    if not isinstance(start, int) or start < 0:
        raise ToolError("start must be a non-negative integer")
    ctx.flags.add(WEB)
    final, ctype, body = get(url.strip())
    text = decode(ctype, body)
    if "html" in ctype:
        text = html_text(text)
    elif "json" in ctype:
        try:
            text = json.dumps(json.loads(text), ensure_ascii=False, separators=(",", ":"))
        except ValueError:
            pass
    part = text[start:start + MAX_CHARS]
    more = (f"\n[{len(text) - start - len(part)} more characters: call again with start={start + len(part)}]"
            if start + len(part) < len(text) else "")
    return f"{final}\n\n{part}{more}" if part else f"{final}\n\n(no text at this position)"


def search_results(page: str, n: int) -> list[tuple[str, str, str]]:
    """(title, url, snippet) from a DuckDuckGo HTML results page."""
    out = []
    for block in re.findall(r'<div class="result results_links.*?(?=<div class="result results_links|\Z)', page,
                            flags=re.S):
        a = re.search(r'class="result__a" href="([^"]+)"[^>]*>(.*?)</a>', block, flags=re.S)
        if not a:
            continue
        href = html.unescape(a.group(1))
        q = urllib.parse.parse_qs(urllib.parse.urlsplit(href).query)
        link = q["uddg"][0] if "uddg" in q else href
        if "duckduckgo.com/y.js" in link:  # ad
            continue
        snip = re.search(r'class="result__snippet"[^>]*>(.*?)</a>', block, flags=re.S)
        clean = lambda s: html.unescape(re.sub(r"<[^>]+>", "", s)).strip()  # noqa: E731
        out.append((clean(a.group(2)), link, clean(snip.group(1)) if snip else ""))
        if len(out) >= n:
            break
    return out


def web_search(args: dict, ctx: Context) -> str:
    query, n = args.get("query"), args.get("max_results") or 8
    if not isinstance(query, str) or not query.strip():
        raise ToolError("query must be a non-empty string")
    if not isinstance(n, int) or not 1 <= n <= 20:
        raise ToolError("max_results must be 1..20")
    ctx.flags.add(WEB)
    _, ctype, body = get(SEARCH_URL + urllib.parse.quote_plus(query.strip()[:300]), accept="text/html")
    results = search_results(decode(ctype, body), n)
    if not results:
        raise ToolError("no results (the search engine may be rate-limiting; try fetch_url on a known source)")
    return "\n\n".join(f"{i}. {t}\n{u}\n{s}" for i, (t, u, s) in enumerate(results, 1))


TEXT_TYPES = {".csv", ".tsv", ".json", ".txt", ".md", ".xml", ".html", ".htm"}
SAFE_TYPES = TEXT_TYPES | {".pdf", ".xlsx", ".docx", ".png", ".jpg", ".jpeg", ".gif", ".webp"}
MAGIC = {".pdf": (b"%PDF-",), ".png": (b"\x89PNG\r\n\x1a\n",), ".jpg": (b"\xff\xd8\xff",),
         ".jpeg": (b"\xff\xd8\xff",), ".gif": (b"GIF87a", b"GIF89a"), ".webp": (b"RIFF",)}
OFFICE = {".xlsx": "xl/", ".docx": "word/"}


def unsafe_reason(name: str, body: bytes) -> str | None:
    """Why a downloaded file must not be saved, or None if it is a safe data/document file."""
    ext = Path(name).suffix.lower()
    if ext not in SAFE_TYPES:
        return f"'{ext or 'no extension'}' files are not allowed; allowed: {', '.join(sorted(SAFE_TYPES))}"
    if ext in TEXT_TYPES:
        if b"\x00" in body[:65536]:
            return "the content is binary, not text"
        try:
            body.decode("utf-8")
        except UnicodeDecodeError:
            try:
                body.decode("latin-1")
            except UnicodeDecodeError:
                return "the content is not text"
        if body.lstrip()[:2] == b"#!":
            return "the content is a script"
        return None
    if ext in MAGIC:
        if not body.startswith(MAGIC[ext]) or (ext == ".webp" and body[8:12] != b"WEBP"):
            return f"the content is not a real {ext} file"
        return None
    try:  # .xlsx / .docx: a zip with the right parts and no macros
        with zipfile.ZipFile(io.BytesIO(body)) as z:
            names = z.namelist()
    except zipfile.BadZipFile:
        return f"the content is not a real {ext} file"
    if "[Content_Types].xml" not in names or not any(n.startswith(OFFICE[ext]) for n in names):
        return f"the content is not a real {ext} file"
    if any(n.lower().endswith((".bin", ".exe", ".dll", ".js", ".vbs", ".ps1", ".sh")) for n in names):
        return "the file contains macros or embedded programs"
    return None


def download_url(args: dict, ctx: Context) -> str:
    url, name = args.get("url"), args.get("save_as")
    if not isinstance(url, str) or not url.strip():
        raise ToolError("url must be a non-empty string")
    if not isinstance(name, str) or not name.strip():
        raise ToolError("save_as must be a file name in the workspace, e.g. data/prices.csv")
    dest = resolve(ctx, name)
    ctx.flags.add(WEB)
    final, ctype, body = get(url.strip(), limit=MAX_DOWNLOAD_BYTES, truncate=False)
    if (why := unsafe_reason(name, body)) is not None:
        raise ToolError(f"not saved: {why}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(body)
    dest.chmod(0o644)  # never executable
    return f"saved {final} to {name} ({len(body) / 2**10:.0f} KiB, {ctype or 'unknown type'})"


WEB_TOOLS = [
    Tool("web_search", "Search the web (read-only). Returns titles, links and snippets; then use fetch_url "
         "to read the pages that matter.",
         {"type": "object", "properties": {"query": {"type": "string"},
                                           "max_results": {"type": "integer", "description": "1..20, default 8"}},
          "required": ["query"]}, web_search),
    Tool("fetch_url", "Read a public web page or data feed (GET only) as text. Useful feeds: stock quote "
         "https://api.nasdaq.com/api/quote/<TICKER>/info?assetclass=stocks ; price history "
         "https://api.nasdaq.com/api/quote/<TICKER>/historical?assetclass=stocks&fromdate=YYYY-MM-DD&limit=N ; "
         "news https://news.google.com/rss/search?q=<words>&hl=en-US&gl=US&ceid=US:en . Long pages come in "
         "parts: pass start to continue.",
         {"type": "object", "properties": {"url": {"type": "string"},
                                           "start": {"type": "integer", "description": "character offset"}},
          "required": ["url"]}, fetch_url),
    Tool("download_url", "Download a public data or document file into the workspace, to analyse it with the "
         "python tool or read_document. Only safe types: csv, tsv, json, txt, md, xml, html, pdf, xlsx, docx, "
         "png, jpg, gif, webp (checked by content; programs, scripts, archives and macro files are refused).",
         {"type": "object", "properties": {"url": {"type": "string"},
                                           "save_as": {"type": "string", "description": "workspace file name"}},
          "required": ["url", "save_as"]}, download_url),
]
