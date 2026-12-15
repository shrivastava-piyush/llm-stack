#!/usr/bin/env bash
# Download GGUF files for calibration into $LLM_MODELS (default ~/llm-data/models).
# Resumable (curl -C -); each file is checked against its expected size.
# Usage: scripts/fetch-models.sh            # default calibration set
set -euo pipefail

DEST="${LLM_MODELS:-$HOME/llm-data/models}"
mkdir -p "$DEST"

# url  expected_bytes   (sizes from sim/quants.py)
FILES=(
  "https://huggingface.co/ggml-org/gpt-oss-20b-GGUF/resolve/main/gpt-oss-20b-MXFP4.gguf 12109566624"
  "https://huggingface.co/unsloth/Qwen3.5-35B-A3B-GGUF/resolve/main/Qwen3.5-35B-A3B-UD-IQ4_XS.gguf 17486174848"
  "https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q4_K_M.gguf 2740937888"
  "https://huggingface.co/unsloth/Qwen3.5-35B-A3B-GGUF/resolve/main/mmproj-F16.gguf 899283648 mmproj-Qwen3.5-35B-A3B-F16.gguf"
)

for entry in "${FILES[@]}"; do
  read -r url size name <<<"$entry"  # name: optional local file name (default: from the URL)
  out="$DEST/${name:-$(basename "$url")}"
  if [[ -f "$out" && $(stat -c %s "$out") -eq $size ]]; then
    echo "ok (cached)  $(basename "$out")"; continue
  fi
  echo "fetch        $(basename "$out")"
  # HTTP/1.1: HF CDN sometimes resets HTTP/2 streams (curl exit 92); resume on any error
  curl -fL --http1.1 --retry 20 --retry-all-errors --retry-delay 10 -C - -o "$out" "$url"
  got=$(stat -c %s "$out")
  [[ $got -eq $size ]] || { echo "SIZE MISMATCH $out: $got != $size" >&2; exit 1; }
  echo "ok           $(basename "$out")"
done
