# Step 4 design: agent loop, tools, sandbox (slice 1 of 2)

Slice 1 (this doc): a job can use tools in a sandbox and finish with a checked answer.
Slice 2 (later): hub — schedules, timeouts, GPU lease, retries policy, routing.

## Pieces (one module each, a test file each)

| Module | What | Notes |
|---|---|---|
| `agent/backends.py` | `ToolCall` gains `id` | needed to send tool results back (`role: tool`, `tool_call_id`) |
| `tools/base.py` | `Tool(name, description, parameters, run)`; `Registry` → OpenAI schemas, `call(name, args, ctx) -> str` | unknown tool / bad args → error text back to the model, never an exception out of the loop |
| `tools/files.py` | `read_file`, `write_file`, `list_files` | paths resolved inside the job workspace only; `..`, absolute paths and symlinks out are refused |
| `tools/sandbox.py` + `tools/python_tool.py` | `python` tool: runs code in Docker | `docker run --rm --network none --read-only --tmpfs /tmp --memory 2g --cpus 2 --pids-limit 256 --user uid:gid -v <workspace>:/work -w /work llm-sandbox python -c …`; wall timeout 120 s (estimate), output capped at 20 000 chars |
| `deploy/sandbox/Dockerfile` | `python:3.12-slim` + pinned numpy, pandas | built by `deploy/sandbox/build.sh`, no sudo (user is in the docker group) |
| `agent/loop.py` | `run_agent(backend, task, registry, ctx, max_steps=20) -> AgentResult` | loop: chat with tools → run each tool call → append results → until a reply has no tool calls (= final answer) or `max_steps` (= fail). Every model call through `audit.audited_chat`. Transcript saved to the workspace |
| `agent/jobs.py` | `tools` column (0/1), migrated like `chat_jobs` | |
| `agent/worker.py` | jobs with `tools=1` → `run_agent`, workspace `~/llm-data/jobs/<id>/` | |
| `agent/cli.py` | `submit TEXT [--agent gpu|cpu] [--tools] [--file F…]`, `status ID`, `list` | `--file` copies inputs into the workspace |
| `trials/tasks/agent_finance.json` + runner support | test finance job | made-up price CSV; known CAGR, max drawdown, annualised volatility, computed by hand in the test |

## Rules
- Numbers come from code: the system prompt for tool jobs says to compute with the `python` tool, not in its head.
- Routing (from the CPU trial): input over ~24K tokens (estimate: chars / 4) goes to the GPU agent, never the CPU.
- The sandbox has no network and no home directory. Market data (yfinance, FRED) will be a host-side tool later.
- Thinking budget: tool jobs use max_tokens ≥ 4096 per call (Qwen thinking budget 2048).
