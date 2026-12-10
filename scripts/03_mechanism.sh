#!/usr/bin/env bash
# Stage 3 (completion direction) for one model, in the order used for the paper.
#   bash scripts/03_mechanism.sh qwen3.5-27b|qwen3-8b        (weights in models/, see stage3/README.md)
# One 80 GB GPU. Every step writes to outputs/stage3/MODEL/; rerun with RESUME=--resume after an interruption.
set -euo pipefail
M=${1:?usage: scripts/03_mechanism.sh qwen3.5-27b|qwen3-8b}
cd "$(dirname "$0")/.."
export PYTHONPATH=src:.
PY=${PYTHON:-python}
R=${RESUME:-}
case "$M" in
  qwen3.5-27b) DOSES=2,4; EXTRA=() ;;
  qwen3-8b)    DOSES=1,2; EXTRA=(--capability-attempts 4 --max-context-tokens 36864) ;;
  *) echo "unknown model $M"; exit 2 ;;
esac
run() { echo "== $* ($(date +%T))"; $PY -B -m stage3.run "$@"; }
[ -s outputs/stage3/contexts/l4.jsonl ] || run prepare
run smoke        --model "$M"
run capture      --model "$M" $R
run directions   --model "$M"
run select       --model "$M"
run summarize    --model "$M"
run matched-refs --model "$M"
run steer   --model "$M" --matched --tag matched --add-coefs "$DOSES" $R
run rollout --model "$M" --matched --tag matched --add-coefs "$DOSES" --phases core ${EXTRA[@]+"${EXTRA[@]}"} $R
run summarize    --model "$M" --tag matched
echo "done: outputs/stage3/$M/summary.md (T1) and matched_summary.md (T2-T4)"
