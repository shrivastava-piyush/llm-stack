#!/usr/bin/env bash
# Start the Tuwunel container (no sudo). Data and config in ~/llm-data/tuwunel; image pinned by version.
# Usage: deploy/tuwunel/setup.sh [--registration on|off]
set -euo pipefail
IMAGE="ghcr.io/matrix-construct/tuwunel@sha256:d63ce59869f341c09ee89e3a4e355147b18488f9293cc78bc9ab14ff2036f2b5"  # v2.1.0 (no version tag published; pinned by digest)
DATA="$HOME/llm-data/tuwunel"
here="$(cd "$(dirname "$0")" && pwd)"
reg="${2:-off}"; [[ "${1:-}" == "--registration" ]] || reg=off

host_file="$HOME/llm-data/.tailnet-host"
[[ -s $host_file ]] || tailscale status --json | python3 -c \
  "import sys,json; print(json.load(sys.stdin)['Self']['DNSName'].rstrip('.'))" > "$host_file"
mkdir -p "$DATA/db"
[[ -s $DATA/registration-token ]] || (umask 077; head -c 24 /dev/urandom | base64 | tr -d '/+=' > "$DATA/registration-token")
sed "s/@SERVER_NAME@/$(cat "$host_file")/" "$here/tuwunel.example.toml" > "$DATA/tuwunel.toml"
[[ $reg == on ]] && sed -i '/^\[global.registration\]/,/^\[/{s/^enable = false.*/enable = true/}' "$DATA/tuwunel.toml"

docker rm -f tuwunel >/dev/null 2>&1 || true
docker run -d --name tuwunel --restart unless-stopped --user "$(id -u):$(id -g)" \
  -e TUWUNEL_CONFIG=/data/tuwunel.toml -p 127.0.0.1:8008:8008 -v "$DATA:/data" "$IMAGE" >/dev/null  # env, so the image health check finds the config too
for _ in $(seq 30); do curl -sf http://127.0.0.1:8008/_matrix/client/versions >/dev/null && break; sleep 1; done
curl -sf http://127.0.0.1:8008/_matrix/client/versions >/dev/null && echo "tuwunel up (registration $reg)" || { docker logs --tail 30 tuwunel; exit 1; }
