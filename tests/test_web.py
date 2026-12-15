import pytest

from tools import web
from tools.base import Context, ToolError
from tools.host import run_command
from tools.hostfiles import delete_path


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
                    return "http://127.0.0.1/secret" if k == "Location" else d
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


def test_after_web_content_changes_need_the_owner(tmp_path, monkeypatch):
    from tools import hostfiles
    monkeypatch.setattr(hostfiles, "protected", lambda p: False)  # an ordinary file
    asked = []
    ctx = Context(tmp_path, approve=lambda c, r: asked.append(c) or "denied", flags={"web"})
    assert "not run" in run_command({"command": "rm -rf ~/.cache/nonexistent-llm-test"}, ctx)
    f = tmp_path / "x.txt"
    f.write_text("x")
    assert "needs approval after reading web content" in delete_path({"path": str(f)}, ctx)
    assert f.exists() and len(asked) == 2
    assert run_command({"command": "uptime"}, ctx).startswith("exit 0")  # reading stays automatic
    assert len(asked) == 2
