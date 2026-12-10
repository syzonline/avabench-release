#!/usr/bin/env bash
# Statistics, figures and tables of the paper from the records under outputs/.
#   bash scripts/04_paper_outputs.sh      (needs the [analysis] extra)
# Writes outputs/analysis/ (behavioral statistics) and outputs/paper/{figures,tables,data}/.
# Each group runs when its inputs exist: outputs/behavior/ (five models), outputs/validation/, outputs/stage3/.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src:.
PY=${PYTHON:-python}
paper() { for s in "$@"; do echo "   analysis/paper/$s.py"; (cd analysis/paper && $PY -B "$s.py" >/dev/null); done; }

if [ -d outputs/behavior ]; then
  echo "[behavior] statistics, Table 2, Tables 8-10, behavior plots"
  $PY -B analysis/behavior_compare.py --out outputs/analysis/behavior_compare.md --csv-dir outputs/analysis >/dev/null
  paper tab_conditions tab_behavior fig_structural fig_semantic
else echo "[behavior] skipped: no outputs/behavior/"; fi

if [ -f outputs/validation/l3_validation/report.json ] && [ -f outputs/validation/l4_validation/report.json ]; then
  echo "[validation] Tables 4-7"; paper tab_validation
else echo "[validation] skipped: run scripts/01_build_and_verify.sh first"; fi

if [ -f outputs/stage3/qwen3.5-27b/matched_summary.json ] && [ -f outputs/stage3/qwen3-8b/matched_summary.json ]; then
  echo "[mechanism] Figure 3, Figure 4, Table 3"; paper fig_mechanism fig_mechanism_appendix tab_mechanism
else echo "[mechanism] skipped: run scripts/03_mechanism.sh for both models first"; fi
echo "outputs: outputs/analysis/, outputs/paper/"
