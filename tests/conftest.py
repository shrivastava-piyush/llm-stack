"""Shared fixtures: a fake llama-server on localhost."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from agent.backends import Backend

LLAMA_REPLY = {  # shape of a llama-server /v1/chat/completions response
    "model": "gpt-oss-20b",
    "choices": [{"message": {"role": "assistant", "content": "hello", "reasoning_content": "hmm"}}],
    "usage": {"prompt_tokens": 12, "completion_tokens": 3, "prompt_tokens_details": {"cached_tokens": 4}},
    "timings": {"predicted_per_second": 150.0, "cache_n": 4},
}


class FakeLlama(BaseHTTPRequestHandler):
    seen: list[dict] = []
    reply: dict = LLAMA_REPLY
    queue: list[dict] = []  # replies served in order before falling back to `reply`

    def do_GET(self):
        self.send_response(200 if self.path == "/health" else 404)
        self.end_headers()

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeLlama.seen.append(body)
        out = json.dumps(FakeLlama.queue.pop(0) if FakeLlama.queue else FakeLlama.reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


@pytest.fixture
def backend():
    srv = HTTPServer(("127.0.0.1", 0), FakeLlama)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    FakeLlama.seen = []
    FakeLlama.reply = LLAMA_REPLY
    FakeLlama.queue = []
    yield Backend("gpu", f"http://127.0.0.1:{srv.server_port}")
    srv.shutdown()


@pytest.fixture(autouse=True)
def _isolated_claude_usage(tmp_path, monkeypatch):
    """Tests never read the owner's real Claude usage or budget."""
    from agent import usage_guard
    monkeypatch.setattr(usage_guard, "CLAUDE_STATE", tmp_path / "no-claude.json")
    monkeypatch.setattr(usage_guard, "BUDGET_FILE", tmp_path / "claude_budget.json")
