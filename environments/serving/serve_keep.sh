#!/bin/bash
# Keep the evaluation server up during a full run: restart serve_qwen35.sh whenever it
# exits (30 s pause).  Stop with:  touch "$SERVE_ROOT/STOP_SERVE"  and kill the vllm process.
#   setsid nohup bash environments/serving/serve_keep.sh > /dev/null 2>&1 < /dev/null &
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
SERVE_ROOT=${SERVE_ROOT:-$HOME/avabench-serving}
LOG_DIR=${LOG_DIR:-$SERVE_ROOT/logs}
mkdir -p "$LOG_DIR"
rm -f "$SERVE_ROOT/STOP_SERVE"
while [ ! -e "$SERVE_ROOT/STOP_SERVE" ]; do
  echo "$(date) start" >> "$LOG_DIR/serve_keep.log"
  bash "$HERE/serve_qwen35.sh" final "$@" || true
  echo "$(date) exited" >> "$LOG_DIR/serve_keep.log"
  sleep 30
done
