#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [ -f ".env" ]; then
  set -a
  # shellcheck disable=SC1091
  source ".env"
  set +a
fi

if [ -d ".venv" ]; then
  # shellcheck disable=SC1091
  source ".venv/bin/activate"
fi

mkdir -p logs results artifacts
TS="$(date -u +%Y%m%dT%H%M%SZ)"
LOG_FILE="$SCRIPT_DIR/logs/detached_${TS}.log"
SESSION_NAME="${BENCH_TMUX_SESSION:-qwen4-bench}"

CMD="python3 \"$SCRIPT_DIR/run_benchmarks.py\" $* 2>&1 | tee -a \"$LOG_FILE\""

if command -v tmux >/dev/null 2>&1; then
  if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
    echo "[detached] tmux session '$SESSION_NAME' already exists. Attach with: tmux attach -t $SESSION_NAME"
    exit 1
  fi
  tmux new-session -d -s "$SESSION_NAME" "bash -lc '$CMD'"
  echo "[detached] Launched in tmux session '$SESSION_NAME'."
  echo "[detached] Attach : tmux attach -t $SESSION_NAME"
  echo "[detached] Log    : tail -f $LOG_FILE"
else
  nohup bash -lc "$CMD" >/dev/null 2>&1 &
  PID=$!
  echo "[detached] tmux not found; launched via nohup (PID=$PID)."
  echo "[detached] Log    : tail -f $LOG_FILE"
fi
