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
export LBA_MODEL="${LBA_MODEL:-Qwen/Qwen3.8-27B}"
export LBA_DTYPE="${LBA_DTYPE:-auto}"
export LBA_GPU_IDLE_TIMEOUT_MINUTES="${LBA_GPU_IDLE_TIMEOUT_MINUTES:-10}"

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  export CUDA_VISIBLE_DEVICES
fi

echo "Starting DramaQA Q2Q Web UI..."
echo "  Python : ${PYTHON_BIN}"
echo "  URL    : http://${LBA_HOST}:${LBA_PORT}"
echo "  Model  : ${LBA_MODEL} (dtype=${LBA_DTYPE})"
echo "  GPUs   : ${CUDA_VISIBLE_DEVICES:-all}"

exec "$PYTHON_BIN" web_app.py
