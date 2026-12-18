#!/usr/bin/env bash
# Install and start the llm-stack user services (no sudo). Assumes the repo is at ~/llm-stack.
# To also start them at boot without a login, run once: sudo loginctl enable-linger "$USER"
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
dest="$HOME/.config/systemd/user"
units=(llm-gpu-server.service llm-gpu-worker.service llm-cpu-server.service llm-cpu-worker.service llm-chat-bot.service llm-claude-worker.service llm-console.service llm-telemetry.service)

if pgrep -x llama-server >/dev/null && ! systemctl --user is-active --quiet llm-gpu-server; then
  echo "A llama-server started by hand is running; stop it first: kill \$(pgrep -x llama-server)" >&2
  exit 1
fi
mkdir -p "$dest"
for u in "${units[@]}"; do install -m 644 "$here/systemd-user/$u" "$dest/$u"; done
systemctl --user daemon-reload
systemctl --user enable --now "${units[@]}"
systemctl --user --no-pager status "${units[@]}" | grep -E "●|Active:"
mkdir -p "$HOME/.local/bin" && ln -sfn "$(dirname "$here")/scripts/llm" "$HOME/.local/bin/llm"
loginctl show-user "$USER" -p Linger
