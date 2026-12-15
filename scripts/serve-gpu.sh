#!/usr/bin/env bash
# Start llama-server for the GPU agent on localhost only (the MCP server talks to it).
# Usage: scripts/serve-gpu.sh [gpt-oss|qwen35]      (default: qwen35 if downloaded, else gpt-oss)
# Slots and context come from the simulator (q8_0 KV, fits in 23.3 GiB):
#   gpt-oss-20b MXFP4          2 slots x 128K
#   Qwen3.5-35B-A3B UD-IQ4_XS  2 slots x 256K
# Images: if the profile's vision projector (mmproj) is downloaded, it is loaded on the CPU
# (--no-mmproj-offload): the GPU is full at 2 x 256K, so image encoding uses system RAM instead of VRAM.
set -euo pipefail

MODELS="${LLM_MODELS:-$HOME/llm-data/models}"
BIN="${LLAMA_SRC:-$HOME/llm-data/src/llama.cpp}/build-cuda/bin/llama-server"
PORT="${LLM_GPU_PORT:-8080}"

profile="${1:-}"
if [[ -z $profile ]]; then
  [[ -f $MODELS/Qwen3.5-35B-A3B-UD-IQ4_XS.gguf ]] && profile=qwen35 || profile=gpt-oss
fi
case $profile in
  gpt-oss) model=gpt-oss-20b-MXFP4.gguf;        slots=2; ctx_per_slot=131072; mmproj= ;;
  qwen35)  model=Qwen3.5-35B-A3B-UD-IQ4_XS.gguf; slots=2; ctx_per_slot=262144
           mmproj=mmproj-Qwen3.5-35B-A3B-F16.gguf ;;
  *) echo "unknown profile: $profile (gpt-oss|qwen35)" >&2; exit 2 ;;
esac
[[ -f $MODELS/$model ]] || { echo "missing $MODELS/$model (scripts/fetch-models.sh)" >&2; exit 1; }
vision=(--no-mmproj)
[[ -n $mmproj && -f $MODELS/$mmproj ]] && vision=(--mmproj "$MODELS/$mmproj" --no-mmproj-offload)

exec "$BIN" -m "$MODELS/$model" -a "$profile" --host 127.0.0.1 --port "$PORT" \
  -ngl 99 -fa on -ctk q8_0 -ctv q8_0 \
  -np "$slots" -c $((slots * ctx_per_slot)) --jinja --metrics "${vision[@]}" \
  --reasoning-budget 2048  # thinking counts toward max_tokens: leave room for the answer
