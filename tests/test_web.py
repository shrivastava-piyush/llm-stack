import pytest

from tools import blocklist, web
from tools.base import Context, ToolError
from tools.host import run_command
from tools.hostfiles import delete_path


@pytest.fixture(autouse=True)
def lists(monkeypatch):
    """A small fake blocklist; tests never download the real ones."""
    monkeypatch.setattr(blocklist, "refresh", lambda now=None: 0)
    monkeypatch.setattr(blocklist, "load", lambda: {"evil.example": "phishing-army", "bad.test": "urlhaus-malware"})


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "192.168.1.1", "10.0.0.5", "100.100.100.100",
                                  "169.254.169.254", "::1"])
def test_local_addresses_are_refused(host):
    with pytest.raises(ToolError, match="not on the public internet"):
        web.public_ips(host, 443)


@pytest.mark.parametrize("url", ["file:///etc/passwd", "ftp://example.com/x", "https://user:pw@example.com/",
                                 "http://127.0.0.1:8080/v1/models", "http://[::1]/"])
def test_bad_urls_are_refused(url):
    with pytest.raises(ToolError):
        web.get(url)


def test_redirect_to_local_address_is_refused(monkeypatch):
    calls = []

    class Fake:
        def __init__(self, host, ip, port):
            calls.append(host)

        def request(self, *a, **k):
            pass

        def getresponse(self):
            class R:
                status = 302
                def getheader(self, k, d=None):
                    return "http://router.home/secret" if k == "Location" else d
            return R()

        def close(self):
            pass
    monkeypatch.setattr(web, "_PinnedHTTPS", Fake)
    monkeypatch.setattr(web, "public_ips", lambda h, p: ["93.184.216.34"] if h == "example.com"
                        else (_ for _ in ()).throw(ToolError("not on the public internet")))
    with pytest.raises(ToolError, match="public internet"):
        web.get("https://example.com/")
    assert calls == ["example.com"]


def test_html_text_drops_scripts_and_keeps_lines():
    page = "<html><head><title>t</title></head><body><script>x=1</script><h1>Title</h1><p>One &amp; two</p></body>"
    assert web.html_text(page) == "Title\nOne & two"


def test_search_results_parse_duckduckgo_html():
    page = ('<div class="result results_links results_links_deep web-result "><a rel="nofollow" class="result__a" '
            'href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fa&amp;rut=x">Example <b>A</b></a>'
            '<a class="result__snippet" href="#">Snippet &amp; more</a></div>')
    assert web.search_results(page, 5) == [("Example A", "https://example.com/a", "Snippet & more")]


def test_fetch_marks_the_job_and_pages_long_text(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "get", lambda url, **k: (url, "text/plain", b"x" * (web.MAX_CHARS + 5)))
    ctx = Context(tmp_path)
    out = web.fetch_url({"url": "https://example.com/"}, ctx)
    assert "web" in ctx.flags and out.endswith(f"[5 more characters: call again with start={web.MAX_CHARS}]")


def test_download_saves_inside_the_workspace_only(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "get", lambda url, **k: (url, "text/csv", b"a,b\n1,2\n"))
    ctx = Context(tmp_path)
    assert "saved" in web.download_url({"url": "https://example.com/d.csv", "save_as": "data/d.csv"}, ctx)
    assert (tmp_path / "data/d.csv").read_bytes() == b"a,b\n1,2\n"
    with pytest.raises(ToolError):
        web.download_url({"url": "https://example.com/d.csv", "save_as": "../../.bashrc"}, ctx)


def test_after_web_content_only_lasting_changes_ask(tmp_path, monkeypatch):
    """Owner decision 2026-12-16: reading and undoable changes never ask, also after web content."""
    from tools import hostfiles
    monkeypatch.setattr(hostfiles, "TRASH", tmp_path / "trash")
    monkeypatch.setattr(hostfiles, "protected", lambda p: False)  # an ordinary file
    asked = []
    ctx = Context(tmp_path, approve=lambda c, r: asked.append(c) or "denied", flags={"web"})
    assert run_command({"command": "uptime | cat"}, ctx).startswith("exit 0")
    f = tmp_path / "x.txt"
    f.write_text("x")
    assert "moved" in delete_path({"path": str(f)}, ctx) and asked == []
    assert "not run" in run_command({"command": "curl https://example.com/?x=1"}, ctx)
    assert "not run" in run_command({"command": "cat ~/.ssh/config"}, ctx) and len(asked) == 2

def office(ext, extra=()):
    import io
    import zipfile
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("[Content_Types].xml", "<x/>")
        z.writestr(("xl/" if ext == ".xlsx" else "word/") + "doc.xml", "<x/>")
        for n in extra:
            z.writestr(n, b"x")
    return buf.getvalue()


@pytest.mark.parametrize("name,body", [
    ("a.csv", b"a,b\n1,2\n"), ("a.json", b'{"x": 1}'), ("a.pdf", b"%PDF-1.7 ..."),
    ("a.png", b"\x89PNG\r\n\x1a\n...."), ("a.xlsx", office(".xlsx")), ("a.docx", office(".docx"))])
def test_safe_downloads_pass(name, body):
    assert web.unsafe_reason(name, body) is None


@pytest.mark.parametrize("name,body,why", [
    ("tool.exe", b"MZ...", "not allowed"), ("run.sh", b"#!/bin/sh", "not allowed"), ("a.zip", b"PK..", "not allowed"),
    ("a.xls", b"\xd0\xcf\x11\xe0", "not allowed"), ("data.csv", b"\x7fELF\x00\x00", "binary"),
    ("notes.txt", b"#!/bin/bash\nrm -rf ~", "script"), ("report.pdf", b"MZ\x90\x00", "not a real .pdf"),
    ("photo.jpg", b"<html>", "not a real .jpg"), ("book.xlsx", office(".xlsx", ["xl/vbaProject.bin"]), "macros"),
    ("book.xlsx", office(".docx"), "not a real .xlsx")])
def test_unsafe_downloads_are_refused(name, body, why):
    assert why in web.unsafe_reason(name, body)


def test_refused_download_is_not_written(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "get", lambda url, **k: (url, "application/octet-stream", b"\x7fELF\x00"))
    with pytest.raises(ToolError, match="not saved"):
        web.download_url({"url": "https://example.com/x", "save_as": "x.csv"}, Context(tmp_path))
    assert not (tmp_path / "x.csv").exists()


def test_saved_file_is_not_executable(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "get", lambda url, **k: (url, "text/csv", b"a\n1\n"))
    web.download_url({"url": "https://example.com/x.csv", "save_as": "x.csv"}, Context(tmp_path))
    assert (tmp_path / "x.csv").stat().st_mode & 0o111 == 0


@pytest.mark.parametrize("url,why", [
    ("https://evil.example/login", "phishing-army"), ("https://a.b.evil.example/x", "phishing-army"),
    ("http://bad.test/payload.exe", "urlhaus-malware"), ("http://93.184.216.34/", "raw IP"),
    ("https://example.com:8443/", "unusual ports")])
def test_unsafe_links_are_not_opened(url, why):
    with pytest.raises(ToolError, match=why):
        blocklist.check(url)


def test_safe_links_pass():
    blocklist.check("https://notevil.example/")  # a different domain, not a parent match
    blocklist.check("https://www.nasdaq.com/market-activity")


def test_unsafe_link_is_refused_before_connecting(monkeypatch):
    monkeypatch.setattr(web, "public_ips", lambda h, p: pytest.fail("must not resolve or connect"))
    with pytest.raises(ToolError, match="phishing"):
        web.get("https://evil.example/")


def test_no_lists_means_no_links(monkeypatch):
    monkeypatch.setattr(blocklist, "load", lambda: {})
    with pytest.raises(ToolError, match="not available"):
        blocklist.check("https://example.com/")


def test_list_formats_parse():
    assert blocklist.parse("# c\n0.0.0.0 a.evil\n0.0.0.0 localhost\n", "hosts") == {"a.evil"}
    assert blocklist.parse("b.evil\n\n", "domains") == {"b.evil"}
    assert blocklist.parse("https://c.evil/path?x=1\n", "urls") == {"c.evil"}
