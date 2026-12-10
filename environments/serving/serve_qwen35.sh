#!/bin/bash
# Serve Qwen3.5-27B through vLLM (OpenAI-compatible) on 127.0.0.1:8000 with the
# configuration of the paper run (chosen by stress_vllm.py on one H800 80 GB):
# bf16 weights and KV cache, prefix caching, MTP speculative decoding with 3 draft
# tokens (standard rejection sampling: the output distribution is unchanged),
# 131072-token context, text only.  The client side is the vLLM provider
# (src/envtoolbench/v2/vllm_local.py, profile "qwen3.5-27b").
#
#   serve_qwen35.sh TAG [extra vllm serve args]      log (appended): $LOG_DIR/vllm_TAG.log
#
# Paths (override with environment variables):
#   SERVE_ROOT  $HOME/avabench-serving          VLLM_VENV  $SERVE_ROOT/venv-vllm
#   MODEL_DIR   $SERVE_ROOT/models/Qwen3.5-27B  (Qwen/Qwen3.5-27B @ 81a287ca484a5e71148f5beb7f367bb5286d70f9)
#   LOG_DIR     $SERVE_ROOT/logs
set -euo pipefail
TAG=${1:?tag}; shift
SERVE_ROOT=${SERVE_ROOT:-$HOME/avabench-serving}
VLLM_VENV=${VLLM_VENV:-$SERVE_ROOT/venv-vllm}
MODEL_DIR=${MODEL_DIR:-$SERVE_ROOT/models/Qwen3.5-27B}
LOG_DIR=${LOG_DIR:-$SERVE_ROOT/logs}
mkdir -p "$LOG_DIR"
export HF_HUB_OFFLINE=1 VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-$SERVE_ROOT/cache/vllm} \
       TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$SERVE_ROOT/cache/triton-vllm} \
       TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$SERVE_ROOT/cache/inductor}
exec "$VLLM_VENV/bin/vllm" serve "$MODEL_DIR" \
  --served-model-name qwen3.5-27b --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 --language-model-only \
  --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --enable-prefix-caching --enable-prompt-tokens-details \
  --max-model-len 131072 --gpu-memory-utilization 0.95 --max-num-seqs 256 --max-num-batched-tokens 16384 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  "$@" >> "$LOG_DIR/vllm_$TAG.log" 2>&1
