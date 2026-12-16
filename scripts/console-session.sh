#!/usr/bin/env bash
# The session inside llm-console.service.
#   create  make the tmux session (ExecStartPost); if its last window closes, tmux exits and systemd rebuilds it
#   run     the window's program: keeps Claude Code running, continuing the latest conversation
# Extra arguments for claude come from CONSOLE_CLAUDE_ARGS in ~/llm-data/console.env (not in the repo).
set -uo pipefail

SOCKET=${CONSOLE_SOCKET:-console}
SESSION=main
DIR=${CONSOLE_DIR:-$HOME}
ENV_FILE=${CONSOLE_ENV:-$HOME/llm-data/console.env}
CLAUDE=${CONSOLE_CLAUDE:-claude}
RETRY_S=${CONSOLE_RETRY_S:-2}
QUICK_S=10   # a run shorter than this counts as a failed start

say() { echo "[console $(date '+%F %T')] $*"; }

create() {
  local i
  for i in $(seq 50); do
    tmux -L "$SOCKET" has-session -t "$SESSION" 2>/dev/null && break
    tmux -L "$SOCKET" new-session -d -s "$SESSION" -c "$DIR" "$(readlink -f "$0") run" 2>/dev/null && break
    sleep 0.1
  done
  tmux -L "$SOCKET" has-session -t "$SESSION" || return 1
  tmux -L "$SOCKET" set -g exit-empty on   # no windows left -> exit -> systemd starts a fresh one
}

# Claude Code open in another terminal in the same conversation: two copies would both write to it.
other_claude() { ps -u "$(id -u)" -o tty=,comm= | awk '$1 != "?" && $2 == "claude"' | grep -q .; }

run() {
  local args=() start rc waited=0 fails=0
  # shellcheck disable=SC1090
  [[ -r $ENV_FILE ]] && . "$ENV_FILE"
  read -ra args <<< "${CONSOLE_CLAUDE_ARGS:-}"
  trap '' INT QUIT   # Ctrl-C reaches Claude, never ends this loop
  cd "$DIR" || return 1
  while :; do
    while other_claude; do
      (( waited )) || say "Claude is open in another terminal; this console takes over when that one closes."
      waited=1; sleep "$RETRY_S"
    done
    waited=0; start=$SECONDS
    if (( fails < 3 )); then
      (trap - INT QUIT; exec "$CLAUDE" "${args[@]}" --continue)
    else   # the saved conversation does not open: start a new one rather than loop forever
      (trap - INT QUIT; exec "$CLAUDE" "${args[@]}")
    fi
    rc=$?
    say "Claude ended (exit $rc) after $((SECONDS - start)) s; starting it again."
    # only Claude's own errors count: closing it (0) or a kill (>128) must never drop the conversation
    if (( rc > 0 && rc < 128 && SECONDS - start < QUICK_S )); then fails=$((fails + 1)); else fails=0; fi
    if (( fails > 5 )); then sleep 30; else sleep "$RETRY_S"; fi
  done
}

case "${1:-}" in
  create) create ;;
  run) run ;;
  *) echo "usage: $0 create|run" >&2; exit 2 ;;
esac
