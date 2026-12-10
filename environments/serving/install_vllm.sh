#!/bin/bash
# Install vLLM 0.34.0 into its own venv (leaves any other environment untouched).
#   SERVE_ROOT=$HOME/avabench-serving [PIP_INDEX=<pip mirror>] bash install_vllm.sh
set -euo pipefail
SERVE_ROOT=${SERVE_ROOT:-$HOME/avabench-serving}
VLLM_VENV=${VLLM_VENV:-$SERVE_ROOT/venv-vllm}
PIP_INDEX=${PIP_INDEX:-https://pypi.org/simple}
PYTHON=${PYTHON:-python3}
"$PYTHON" -m venv "$VLLM_VENV"
"$VLLM_VENV/bin/pip" install -q -U pip uv -i "$PIP_INDEX"
UV_INDEX_URL="$PIP_INDEX" UV_HTTP_TIMEOUT=300 "$VLLM_VENV/bin/uv" pip install --python "$VLLM_VENV/bin/python" "vllm==0.34.0"
"$VLLM_VENV/bin/python" -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, torch.cuda.is_available())"
