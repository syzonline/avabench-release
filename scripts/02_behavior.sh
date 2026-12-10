#!/usr/bin/env bash
# Full behavioral matrix for one model (L4 320x8, L3 400x8, semantic 350x4 = 7,160 interactions).
#   bash scripts/02_behavior.sh MODEL [supervise options, e.g. --limit 2]
# MODEL: deepseek-v4.1-flash | glm-5.3 | qwen3.5-27b | gpt-6-luna | claude-haiku-5-5
# Set AVABENCH_API_KEY (not for the local vLLM server) and, for deepseek/glm, AVABENCH_API_BASE.
# Runs detached; progress in outputs/behavior/MODEL/supervisor_status.json. Rerun the same command to resume.
set -euo pipefail
MODEL=${1:?usage: scripts/02_behavior.sh MODEL [options]}; shift
cd "$(dirname "$0")/.."
exec bash environments/run_model.sh "$MODEL" "outputs/behavior/$MODEL" "$@"
