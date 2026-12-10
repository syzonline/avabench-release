#!/usr/bin/env bash
# Offline checks of the benchmark (CPU only, about 5 minutes):
#   unit tests, suite checksums, byte-for-byte rebuild and certification of L4, certification of L3.
#   bash scripts/01_build_and_verify.sh            (PYTHON=... to choose the interpreter)
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src:.
PY=${PYTHON:-python}
LOG=outputs/validation; mkdir -p "$LOG"

echo "[1/4] unit tests"
$PY -B -m unittest tests.test_resilience tests.test_openai_responses tests.test_anthropic_messages tests.test_run_setup

echo "[2/4] suite checksums"
if command -v sha256sum >/dev/null; then (cd data && sha256sum -c SHA256SUMS); else (cd data && shasum -a 256 -c SHA256SUMS); fi

echo "[3/4] rebuild and certify L4 (R0-R5) into a scratch copy, then compare"
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
cp -R data "$TMP/data"
$PY -B -m environments.build_l4 --data "$TMP/data" | tee "$LOG/build_l4.log" | tail -1
for f in data/structural_l4/*.json; do cmp "$f" "$TMP/data/structural_l4/$(basename "$f")"; done
echo "      data/structural_l4 rebuilt byte for byte"

echo "[4/4] certify L3 (chain validators + reachability certificates)"
$PY -B -m environments.validate_l3 | tee "$LOG/validate_l3.log" | tail -1
grep -q "^FAILURES: 0$" "$LOG/validate_l3.log"

echo "ALL CHECKS PASSED (reports in outputs/validation/)"
