from chat.formatting import rich, to_html


def test_markdown_becomes_html():
    html = to_html("**CCL $28.42** (-2.0%)\n\n- one\n- two\n\n[Nasdaq](https://nasdaq.com)")
    assert "<strong>CCL $28.42</strong>" in html and "<li>one</li>" in html
    assert '<a href="https://nasdaq.com">Nasdaq</a>' in html


def test_raw_html_is_escaped():
    html = to_html('<img src=x onerror=alert(1)> and <a href="http://evil">x</a>')
    assert "<img" not in html and "<a href=\"http://evil\"" not in html and "&lt;img" in html


def test_ampersands_and_comparisons_survive():
    assert "AT&amp;T" in to_html("AT&T") and "x &lt; 5" in to_html("x < 5")


def test_tables():
    assert "<table>" in to_html("| a | b |\n|---|---|\n| 1 | 2 |")


def test_message_keeps_plain_body():
    m = rich("**hi**")
    assert m["body"] == "**hi**" and m["format"] == "org.matrix.custom.html" and "<strong>hi</strong>" in m["formatted_body"]


def test_status_card():
    from chat.bot import status_markdown
    card = status_markdown("gpu: ok (http://127.0.0.1:8080)\ncpu: down (x)\ntoday gpu: 3 calls", {"done": 2})
    assert card.startswith("🖥️ **Status**") and "**GPU model:** ✅ ok" in card and "**CPU model:** 🔴 down" in card
    assert "- today gpu: 3 calls" in card and card.endswith("**Jobs:** done 2")
