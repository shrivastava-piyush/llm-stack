from tools.base import Context, Registry
from tools.system import (SYSTEM_TOOLS, cpu_temp_c, format_gpus, format_ps, gpu_status, meminfo, system_status,
                          top_processes)

ROW = "0, NVIDIA GeForce RTX 3090, 43, 18.52, 200.00, 23427, 24576, 0, 210, 0"


def test_format_gpus_one_line_per_gpu():
    out = format_gpus(f"{ROW}\n1, RTX 4090, 50, 300.4, 450.00, 100, 24564, 99, 2500, 60\n")
    assert out.splitlines() == [
        "GPU 0 NVIDIA GeForce RTX 3090: 43 °C, 19 W of 200 W cap, VRAM 23427/24576 MiB, load 0 %, SM clock 210 MHz, fan 0 %",
        "GPU 1 RTX 4090: 50 °C, 300 W of 450 W cap, VRAM 100/24564 MiB, load 99 %, SM clock 2500 MHz, fan 60 %"]
    assert format_gpus("") == "no NVIDIA GPU found"


def test_gpu_status_uses_a_fixed_read_only_query(tmp_path):
    seen = []
    out = gpu_status({}, Context(tmp_path), query=lambda cmd: seen.append(cmd) or ROW)
    assert out.startswith("GPU 0 NVIDIA GeForce RTX 3090: 43 °C")
    assert seen[0][0] == "nvidia-smi" and seen[0][-1] == "--format=csv,noheader,nounits" and len(seen[0]) == 3


def test_cpu_temp_and_meminfo(tmp_path):
    for i, (name, milli) in enumerate((("nvme", "31850"), ("k10temp", "46000"))):
        d = tmp_path / f"hwmon{i}"
        d.mkdir()
        (d / "name").write_text(name + "\n")
        (d / "temp1_input").write_text(milli + "\n")
    assert cpu_temp_c(tmp_path) == 46.0
    assert cpu_temp_c(tmp_path / "none") is None
    m = tmp_path / "meminfo"
    m.write_text("MemTotal:       33554432 kB\nMemFree:  1 kB\nMemAvailable:   25165824 kB\n")
    assert meminfo(m) == (8.0, 32.0)


def test_system_status_on_this_machine(tmp_path):
    out = system_status({}, Context(tmp_path))
    for key in ("CPU:", "RAM:", "disk (home):", "uptime:", "services:", "models:"):
        assert key in out


def test_registered_without_arguments(tmp_path):
    reg = Registry(SYSTEM_TOOLS)
    assert reg.names() == ["gpu_status", "system_status", "top_processes"]
    assert reg.schemas()[0]["function"]["parameters"]["required"] == []


def test_top_processes(tmp_path):
    ps = "4194304 12.5 llama-server /opt/llama/llama-server -m model.gguf\n1048576 0.3 python python -m chat.bot\n"
    assert format_ps(ps, 1) == "  4.00 GiB   12.5 % CPU  /opt/llama/llama-server -m model.gguf"
    out = top_processes({"top": 2}, Context(tmp_path), query=lambda cmd: ps)
    assert out.splitlines()[2] == "  1.00 GiB    0.3 % CPU  python -m chat.bot"
    assert top_processes({}, Context(tmp_path)).startswith("RAM        CPU        command\n")  # live
