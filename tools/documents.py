"""Reading files the model cannot read as plain text: images (vision call) and documents (PDF, Word, Excel).

- view_image: sends the image and a question to the GPU model (llama-server with its vision projector) in a
  separate call and returns the answer as text, so it works inside any agent loop.
- read_document: extracts text in the Docker sandbox (outside files may be crafted to attack parsers).
"""
from __future__ import annotations

import base64
import json
from contextlib import closing

from agent import audit
from agent.backends import BackendError, default_backends
from tools.base import Context, Tool, ToolError
from tools.files import resolve
from tools.sandbox import clip, run_code

IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp",
               ".gif": "image/gif"}
MAX_IMAGE_BYTES = 20 * 2**20
MAX_DOC_CHARS = 50_000

EXTRACT = r'''
import csv, io, json
path = json.loads(PATH)  # set by read_document, JSON-quoted
ext = path.rsplit(".", 1)[-1].lower()
if ext == "pdf":
    from pypdf import PdfReader
    r = PdfReader(path)
    for i, page in enumerate(r.pages, 1):
        print(f"--- page {i} of {len(r.pages)} ---")
        print(page.extract_text() or "(no text layer: scanned page?)")
elif ext == "docx":
    import docx
    d = docx.Document(path)
    for p in d.paragraphs:
        print(p.text)
    for t, table in enumerate(d.tables, 1):
        print(f"--- table {t} ---")
        for row in table.rows:
            print(" | ".join(c.text for c in row.cells))
elif ext in ("xlsx", "xlsm"):
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    for ws in wb.worksheets:
        print(f"--- sheet {ws.title} ---")
        out = io.StringIO()
        w = csv.writer(out)
        for row in ws.iter_rows(values_only=True):
            w.writerow(["" if v is None else v for v in row])
        print(out.getvalue(), end="")
else:
    print(open(path, encoding="utf-8", errors="replace").read(), end="")
'''


def read_document(args: dict, ctx: Context) -> str:
    target = resolve(ctx, args.get("path", ""))
    if not target.is_file():
        raise ToolError(f"no such file: {args.get('path')}")
    rel = target.relative_to(ctx.workspace.resolve()).as_posix()
    r = run_code(f"PATH = {json.dumps(json.dumps(rel))}\n" + EXTRACT, ctx, timeout_s=120)
    if r.exit_code != 0:
        raise ToolError(f"could not read {rel}: {r.output[-500:]}")
    return clip(r.output, MAX_DOC_CHARS) or "(no text found)"


def view_image(args: dict, ctx: Context) -> str:
    target = resolve(ctx, args.get("path", ""))
    kind = IMAGE_TYPES.get(target.suffix.lower())
    if kind is None:
        raise ToolError(f"not an image type I can read: {target.suffix or '(none)'} "
                        f"(supported: {', '.join(sorted(IMAGE_TYPES))})")
    if not target.is_file():
        raise ToolError(f"no such file: {args.get('path')}")
    if target.stat().st_size > MAX_IMAGE_BYTES:
        raise ToolError(f"image larger than {MAX_IMAGE_BYTES // 2**20} MiB")
    question = str(args.get("question") or "Describe this image in detail, including any text in it.")
    url = f"data:{kind};base64,{base64.b64encode(target.read_bytes()).decode()}"
    messages = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                             {"type": "text", "text": question}]}]
    try:
        with closing(audit.connect()) as con:
            reply = audit.audited_chat(con, f"view_image:{ctx.job_id}", default_backends()["gpu"], messages,
                                       max_tokens=4096, temperature=0.0)
    except BackendError as e:
        raise ToolError(f"vision model unavailable: {e}") from e
    if reply.empty:
        raise ToolError("the vision model gave no answer")
    return reply.text


DOCUMENT_TOOLS = [
    Tool("view_image", "Look at an image file in the workspace (png, jpg, webp, gif) and answer a question "
         "about it: describe it, read text or numbers in it, read a chart or a screenshot.",
         {"type": "object", "properties": {"path": {"type": "string"},
                                           "question": {"type": "string", "description": "what to look for"}},
          "required": ["path"]}, view_image),
    Tool("read_document", "Read the text of a document in the workspace: PDF (per page), Word .docx (text and "
         "tables), Excel .xlsx (each sheet as CSV), or any text file. For images use view_image.",
         {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}, read_document),
]
