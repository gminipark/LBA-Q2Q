#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")"

PYTHON_BIN="${PYTHON_BIN:-/opt/conda/envs/subq/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="$(command -v python3 || command -v python)"
fi

CONDA_LIB_DIR="$(dirname "$(dirname "$PYTHON_BIN")")/lib"
if [[ -d "$CONDA_LIB_DIR" ]]; then
  export LD_LIBRARY_PATH="${CONDA_LIB_DIR}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

export LBA_HOST="${LBA_HOST:-0.0.0.0}"
export LBA_PORT="${LBA_PORT:-7860}"
export LBA_VLLM_URL="${LBA_VLLM_URL:-http://127.0.0.1:8000}"
export LBA_MODEL="${LBA_MODEL:-RedHatAI/Qwen3.8-27B-INT4}"
export LBA_ENABLE_THINKING="${LBA_ENABLE_THINKING:-1}"
export LBA_DTYPE="${LBA_DTYPE:-auto}"
export LBA_GPU_IDLE_TIMEOUT_MINUTES="${LBA_GPU_IDLE_TIMEOUT_MINUTES:-10}"

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  export CUDA_VISIBLE_DEVICES
fi

echo "Starting DramaQA Q2Q Web UI..."
echo "  Python   : ${PYTHON_BIN}"
echo "  URL      : http://${LBA_HOST}:${LBA_PORT}"
echo "  Backend  : ${LBA_VLLM_URL:+vLLM ($LBA_VLLM_URL)}${LBA_VLLM_URL:-Transformers (local)}"
echo "  Model    : ${LBA_MODEL} (thinking=${LBA_ENABLE_THINKING})"

exec "$PYTHON_BIN" web_app.py
