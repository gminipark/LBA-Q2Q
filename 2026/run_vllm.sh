#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")"

CONDA_ENV_BIN="${CONDA_ENV_BIN:-/opt/conda/envs/subq/bin}"
VLLM_BIN="${VLLM_BIN:-${CONDA_ENV_BIN}/vllm}"
CONDA_LIB_DIR="$(dirname "$CONDA_ENV_BIN")/lib"
CU13_LIB_DIR="${CONDA_LIB_DIR}/python3.12/site-packages/nvidia/cu13/lib"

export PATH="${CONDA_ENV_BIN}:${PATH}"
export LD_LIBRARY_PATH="${CONDA_LIB_DIR}:${CU13_LIB_DIR}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"

export VLLM_MODEL="${VLLM_MODEL:-RedHatAI/Qwen3.8-27B-INT4}"
export VLLM_HOST="${VLLM_HOST:-127.0.0.1}"
export VLLM_PORT="${VLLM_PORT:-8000}"
export VLLM_TP="${VLLM_TP:-1}"
export VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-20480}"
export VLLM_GPU_MEM_UTIL="${VLLM_GPU_MEM_UTIL:-0.88}"
export VLLM_MAX_IMAGES="${VLLM_MAX_IMAGES:-16}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

echo "Starting vLLM 4-bit 27B server..."
echo "  Model      : ${VLLM_MODEL}"
echo "  Endpoint   : http://${VLLM_HOST}:${VLLM_PORT}"
echo "  GPUs / TP  : CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} (TP=${VLLM_TP})"
echo "  Max len    : ${VLLM_MAX_MODEL_LEN} | Max images/prompt: ${VLLM_MAX_IMAGES}"

exec "$VLLM_BIN" serve "$VLLM_MODEL" \
  --tensor-parallel-size "$VLLM_TP" \
  --enable-prefix-caching \
  --max-model-len "$VLLM_MAX_MODEL_LEN" \
  --gpu-memory-utilization "$VLLM_GPU_MEM_UTIL" \
  --limit-mm-per-prompt "{\"image\": ${VLLM_MAX_IMAGES}}" \
  --host "$VLLM_HOST" \
  --port "$VLLM_PORT"
