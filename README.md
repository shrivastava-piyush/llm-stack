# llm-stack

A layered local LLM system for a PC with n consumer GPUs. The reference machine today has n = 1 (RTX 3090, 24 GB);
nothing in the framework assumes a single GPU.
Work in progress: only the simulation layer (`sim/`) exists so far.

## sim/ — Layer A (deterministic, no Monte Carlo)

| Module | What it does |
|---|---|
| `sim/hardware.py` | Devices and pools: n GPUs (llama.cpp layer split) or the CPU; memory and step time summed over devices |
| `sim/models.py` | Architectures from official Hugging Face `config.json` files; derived cache sizes and parameter counts |
| `sim/quants.py` | GGUF files: exact sizes and per-tensor-group bytes (`sim/data/gguf_tensor_bytes.json`) |
| `sim/vram.py` | Memory fit: weights + KV cache + linear-attention state + overhead; max context per budget |
| `sim/roofline.py` | Decode tokens/s ≈ usable bandwidth ÷ bytes read per token; power-cap / clock-lock scenarios; calibration |
| `sim/thermal.py` | First-order RC model: one node per GPU + the room; exact least-squares fit; 24 h scenarios |
| `sim/report.py` | Ranked table over model × quant × KV type × context × slots; markdown report |
| `sim/assumptions.py` | Every estimated number, with a note (printed in the report) |
| `sim/fetch_configs.py`, `sim/gguf_header.py` | Re-check configs; read GGUF headers (never weights) |
| `sim/calibrate.py` | Runs `llama-bench` decode tests and fits the roofline's bandwidth efficiency |
| `agent/backends.py`, `agent/audit.py` | llama-server client (stdlib); every model call logged to SQLite in `~/llm-data` |
| `agent/jobs.py`, `agent/worker.py` | SQLite job queue; worker runs queued jobs on one local model |
| `agent/mcp_server.py` | MCP server for Claude Code (`.mcp.json`): `ask_local`, `local_status`, `submit_job`, `job_status` |
| `chat/commands.py`, `chat/bot.py` | Matrix bot: owner's phone <-> job queue (status, jobs, cancel, cpu:, answers in threads) |
| `deploy/tuwunel/` | Tuwunel (Matrix server) in Docker on 127.0.0.1, config template + setup script |
| `deploy/systemd-user/`, `deploy/install-user-units.sh` | User services: GPU and CPU model servers + their job workers, started at boot |
| `scripts/fetch-models.sh`, `scripts/serve-{gpu,cpu}.sh` | Download models; start the GPU / CPU model on localhost |

```sh
python3 -m venv .venv && .venv/bin/pip install pytest
.venv/bin/python -m sim.report [--gpus N]  # prints tables, writes ~/llm-data/sim/layer-a-report*.md
.venv/bin/python -m sim.vram --model qwen3.5-27b --quant Q4_K_M --kv q8_0 --ctx 65536 --slots 2
.venv/bin/python -m sim.roofline --model gpt-oss-20b --quant MXFP4 --fill 4096
.venv/bin/python -m sim.thermal
.venv/bin/pytest
```

No runtime dependencies beyond the Python 3.11+ standard library.

## Contributing

Enable the secret-scanning hook once per clone (needs [gitleaks](https://github.com/gitleaks/gitleaks)):
`git config core.hooksPath .githooks`

Root setup for the target PC (build step 1) is in `deploy/root-setup.sh`; read it before running it.

MIT licence.
