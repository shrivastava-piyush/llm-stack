import sqlite3
import subprocess

from agent import telemetry


def test_parse_handles_na_and_bad_lines():
    rows = telemetry.parse("0, 52, 118.5, 34, 23427\n1, [N/A], [N/A], 0, 10\nx, 1, 2, 3, 4\n\n")
    assert rows == [(0, 52.0, 118.5, 34.0, 23427.0), (1, None, None, 0.0, 10.0)]


def test_read_gpus_survives_missing_nvidia_smi():
    def boom(*a, **k):
        raise FileNotFoundError("nvidia-smi")
    assert telemetry.read_gpus(boom) == []
    ok = lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout="0, 50, 100, 10, 1000\n")  # noqa: E731
    assert telemetry.read_gpus(ok) == [(0, 50.0, 100.0, 10.0, 1000.0)]


def test_record_and_prune():
    con = sqlite3.connect(":memory:")
    telemetry.init(con)
    assert telemetry.record(con, [(0, 50.0, 100.0, 10.0, 1.0)], now=1000.0) == 1
    assert telemetry.record(con, [], now=2000.0) == 0
    assert telemetry.prune(con, now=1000.0 + 401 * 86400) == 1
