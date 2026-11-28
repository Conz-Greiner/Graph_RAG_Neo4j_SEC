#!/usr/bin/env bash
# Launch vLLM serving IBM Granite-3.3-8b-instruct.
#
# Usage:
#   ./deploy/vllm-llm.sh                      # single GPU
#   TENSOR_PARALLEL=4 ./deploy/vllm-llm.sh    # 4-GPU tensor parallel
#   TENSOR_PARALLEL=8 ./deploy/vllm-llm.sh    # 8-GPU tensor parallel
#
# For 34-48 GPU clusters: run this script on multiple nodes, each with
# TENSOR_PARALLEL=4 or 8, and put a load balancer (nginx/HAProxy) in front.

set -euo pipefail

MODEL="${MODEL:-ibm-granite/granite-3.3-8b-instruct}"
PORT="${PORT:-8000}"
TENSOR_PARALLEL="${TENSOR_PARALLEL:-1}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.9}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
SERVED_NAME="${SERVED_NAME:-granite-8b}"

echo "Launching vLLM serving ${MODEL}"
echo "  port:                ${PORT}"
echo "  tensor-parallel-size: ${TENSOR_PARALLEL}"
echo "  gpu-memory-utilization: ${GPU_MEMORY_UTILIZATION}"
echo "  max-model-len:       ${MAX_MODEL_LEN}"
echo "  served-model-name:   ${SERVED_NAME}"

exec vllm serve "${MODEL}" \
  --port "${PORT}" \
  --tensor-parallel-size "${TENSOR_PARALLEL}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --served-model-name "${SERVED_NAME}" \
  --trust-remote-code \
  --dtype auto