import base64
import sqlite3

import tools.documents as docs
from agent.backends import chat
from tests.conftest import FakeLlama
from tests.test_sandbox import needs_docker
from tools.base import Context, Registry
from tools.sandbox import run_code

PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==")


def test_view_image_sends_the_picture(backend, tmp_path, monkeypatch):
    monkeypatch.setattr(docs, "default_backends", lambda: {"gpu": backend})
    monkeypatch.setattr(docs.audit, "connect", lambda: sqlite3.connect(":memory:"))
    monkeypatch.setattr(docs.audit, "audited_chat", lambda con, caller, b, messages, **kw: chat(b, messages, **kw))
    (tmp_path / "chart.png").write_bytes(PNG)
    reg = Registry(docs.DOCUMENT_TOOLS)
    assert reg.call("view_image", {"path": "chart.png", "question": "what colour?"}, Context(tmp_path)) == "hello"
    content = FakeLlama.seen[0]["messages"][0]["content"]
    assert content[0]["image_url"]["url"].startswith("data:image/png;base64,iVBOR")
    assert content[1] == {"type": "text", "text": "what colour?"}
    assert reg.call("view_image", {"path": "notes.txt"}, Context(tmp_path)).startswith("error: not an image type")
    assert reg.call("view_image", {"path": "../x.png"}, Context(tmp_path)) == "error: path escapes workspace"


MAKE_FILES = """
import docx, openpyxl
d = docx.Document(); d.add_paragraph("Quarterly report"); t = d.add_table(rows=1, cols=2)
t.rows[0].cells[0].text = "revenue"; t.rows[0].cells[1].text = "1200"; d.save("r.docx")
wb = openpyxl.Workbook(); ws = wb.active; ws.title = "Q1"; ws.append(["month", "sales"]); ws.append(["Jan", 10]); wb.save("s.xlsx")
from pypdf import PdfWriter
w = PdfWriter(); w.add_blank_page(width=200, height=200); w.write("blank.pdf")
"""


@needs_docker
def test_read_document_formats(tmp_path):
    ctx = Context(tmp_path)
    assert run_code(MAKE_FILES, ctx).exit_code == 0
    reg = Registry(docs.DOCUMENT_TOOLS)
    assert reg.call("read_document", {"path": "r.docx"}, ctx) == "Quarterly report\n--- table 1 ---\nrevenue | 1200\n"
    assert reg.call("read_document", {"path": "s.xlsx"}, ctx) == "--- sheet Q1 ---\nmonth,sales\nJan,10\n"
    assert "page 1 of 1" in reg.call("read_document", {"path": "blank.pdf"}, ctx)
    (tmp_path / "n.md").write_text("# hi\n")
    assert reg.call("read_document", {"path": "n.md"}, ctx) == "# hi\n"
    (tmp_path / "bad.pdf").write_text("not a pdf")
    assert reg.call("read_document", {"path": "bad.pdf"}, ctx).startswith("error: could not read bad.pdf")
    assert reg.call("read_document", {"path": "missing.pdf"}, ctx) == "error: no such file: missing.pdf"
