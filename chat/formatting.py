"""Rich chat messages: the assistant writes Markdown; Element shows it as formatted HTML.

The plain `body` keeps the Markdown text (shown by clients without HTML, and in notifications); the
`formatted_body` is HTML limited to what Matrix clients render. Raw HTML from the model is escaped, so a web
page quoted in an answer cannot inject markup or links of its own beyond Markdown.
"""
from __future__ import annotations

import markdown

EXTENSIONS = ["tables", "fenced_code", "sane_lists", "nl2br"]


def to_html(text: str) -> str:
    """Markdown -> HTML for Matrix (`<` escaped first, so only Markdown produces tags)."""
    safe = text.replace("&", "&amp;").replace("<", "&lt;")
    return markdown.markdown(safe, extensions=EXTENSIONS, output_format="html").strip()


def rich(text: str) -> dict:
    """A formatted m.text message."""
    return {"msgtype": "m.text", "body": text, "format": "org.matrix.custom.html", "formatted_body": to_html(text)}
