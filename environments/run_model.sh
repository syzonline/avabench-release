#!/usr/bin/env bash
# Full behavioral matrix for one model, kept running by environments/supervise.py.
#
#   bash environments/run_model.sh MODEL OUTPUT_DIR [supervise options]
#
# MODEL: deepseek-v4.1-flash | glm-5.3 (DeepInfer) | qwen3.5-27b (local vLLM server,
# see environments/serving/) | gpt-6-luna (OpenAI Responses) | claude-haiku-5-5
# (Anthropic Messages).  Every model runs the
# same stages (L4 320x8, L3 400x8, semantic 350x4), conditions, budget rule and
# 49,152-token cap; how the model is reached (provider, endpoint, transport,
# concurrency, sampling extras) comes from environments/models.json, so only
# MODEL and OUTPUT_DIR change between models.  Set AVABENCH_API_KEY for the API
# providers (the local vLLM server needs none) and AVABENCH_API_BASE for the
# Chat Completions gateway of deepseek-v4.1-flash and glm-5.3.  Compare two runs with
#   python3 -m environments.check_protocol OUT_A OUT_B
#
# The process is detached (nohup) and keeps the machine awake (caffeinate, macOS)
# until the supervisor exits.  DeepInfer runs share the rate state file, so --rpm is
# the total for all processes on the key.
set -euo pipefail

MODEL=${1:?model}
OUT=${2:?output directory}
shift 2

cd "$(dirname "$0")/.."
mkdir -p "$OUT"
export PYTHONPATH=src
KEEP_AWAKE=()
if command -v caffeinate >/dev/null 2>&1; then
  KEEP_AWAKE=(caffeinate -ims)
fi
nohup ${KEEP_AWAKE[@]+"${KEEP_AWAKE[@]}"} python3 -B -m environments.supervise \
  --model "$MODEL" --output "$OUT" "$@" >> "$OUT/supervisor.out" 2>&1 &
echo "$!" > "$OUT/supervisor.pid"
echo "started $MODEL (pid $(cat "$OUT/supervisor.pid")); progress: $OUT/supervisor_status.json, $OUT/*_run_report.md"
