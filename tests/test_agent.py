import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from agent import audit
from agent.backends import Backend, BackendError, chat, parse_reply
from agent.mcp_server import ask, build_server, status

LLAMA_REPLY = {  # shape of a llama-server /v1/chat/completions response
    "model": "gpt-oss-20b",
    "choices": [{"message": {"role": "assistant", "content": "hello", "reasoning_content": "hmm"}}],
    "usage": {"prompt_tokens": 12, "completion_tokens": 3, "prompt_tokens_details": {"cached_tokens": 4}},
    "timings": {"predicted_per_second": 150.0, "cache_n": 4},
}


class FakeLlama(BaseHTTPRequestHandler):
    seen: list[dict] = []

    def do_GET(self):
        self.send_response(200 if self.path == "/health" else 404)
        self.end_headers()

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeLlama.seen.append(body)
        out = json.dumps(LLAMA_REPLY).encode()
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
    yield Backend("gpu", f"http://127.0.0.1:{srv.server_port}")
    srv.shutdown()


@pytest.fixture
def con(tmp_path):
    return audit.connect(tmp_path / "audit.db")


DOWN = Backend("cpu", "http://127.0.0.1:9")  # discard port: nothing listens


def test_parse_reply_ignores_reasoning():
    r = parse_reply(LLAMA_REPLY, 1.5)
    assert (r.text, r.prompt_tokens, r.completion_tokens, r.cached_tokens) == ("hello", 12, 3, 4)
    assert r.gen_tps == 150.0 and "150 tok/s" in r.footer()


def test_chat_round_trip(backend):
    r = chat(backend, [{"role": "user", "content": "hi"}], max_tokens=7)
    assert r.text == "hello"
    assert FakeLlama.seen[0]["max_tokens"] == 7
    assert backend.health() == "ok" and DOWN.health() == "down"


def test_chat_unreachable_raises():
    with pytest.raises(BackendError):
        chat(DOWN, [{"role": "user", "content": "hi"}], timeout=2)


def test_ask_logs_success_and_failure(backend, con):
    backends = {"gpu": backend, "cpu": DOWN}
    out = ask(backends, con, "hi", system="be brief")
    assert out.startswith("hello") and "12 in" in out
    assert FakeLlama.seen[0]["messages"][0] == {"role": "system", "content": "be brief"}
    assert ask(backends, con, "hi", agent="cpu").startswith("error:")
    assert ask(backends, con, "hi", agent="tpu").startswith("error: unknown agent")
    rows = con.execute("SELECT backend, ok, prompt_tokens FROM model_calls ORDER BY id").fetchall()
    assert rows == [("gpu", 1, 12), ("cpu", 0, None)]
    assert audit.totals(con)["gpu"] == (1, 12, 3)


def test_status(backend, con):
    ask({"gpu": backend}, con, "hi")
    s = status({"gpu": backend, "cpu": DOWN}, con)
    assert "gpu: ok" in s and "cpu: down" in s and "today gpu: 1 calls" in s


def test_server_builds(backend, tmp_path):
    assert build_server({"gpu": backend}, tmp_path / "a.db") is not None
