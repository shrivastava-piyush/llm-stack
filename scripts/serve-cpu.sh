#!/usr/bin/env bash
# Start llama-server for the CPU agent (checker / light work) on localhost only.
# Qwen3.5-4B Q4_K_M, 1 slot x 96K, q8_0 KV: 4.7 GiB by the simulator (owner's budget: 5 GiB).
set -euo pipefail

MODELS="${LLM_MODELS:-$HOME/llm-data/models}"
BIN="${LLAMA_SRC:-$HOME/llm-data/src/llama.cpp}/build-cpu/bin/llama-server"
PORT="${LLM_CPU_PORT:-8081}"
model=Qwen3.5-4B-Q4_K_M.gguf
[[ -f $MODELS/$model ]] || { echo "missing $MODELS/$model (scripts/fetch-models.sh)" >&2; exit 1; }

exec "$BIN" -m "$MODELS/$model" -a qwen3.5-4b --host 127.0.0.1 --port "$PORT" \
  -t "$(nproc)" -fa on -ctk q8_0 -ctv q8_0 -np 1 -c 98304 --jinja --metrics \
  --reasoning off  # a checker needs short direct answers; thinking ate whole budgets
