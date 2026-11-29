#!/usr/bin/env bash
# Launch vLLM serving IBM Granite-4.2-8b.
#
# Granite 4.x uses a hybrid Mamba-Transformer architecture. vLLM 0.6+ supports
# it natively, but requires --trust-remote-code and bfloat16 dtype.
#
# Usage:
#   ./deploy/vllm-llm.sh                              # single GPU, standalone
#   SHARED_GPU=1 ./deploy/vllm-llm.sh                 # single GPU, shared with embedder
#   TENSOR_PARALLEL=4 ./deploy/vllm-llm.sh            # 4-GPU tensor parallel (standalone)

set -euo pipefail

MODEL="${MODEL:-ibm-granite/granite-4.2-8b}"
PORT="${PORT:-8000}"
TENSOR_PARALLEL="${TENSOR_PARALLEL:-1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
SERVED_NAME="${SERVED_NAME:-granite-4.2-8b}"

# Memory budgeting for shared-GPU mode (40GB VRAM: LLM gets 65%, embedder gets 15%)
if [ "${SHARED_GPU:-0}" = "1" ]; then
  GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.65}"
else
  GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"
fi

echo "Launching vLLM serving ${MODEL}"
echo "  port:                  ${PORT}"
echo "  tensor-parallel-size:  ${TENSOR_PARALLEL}"
echo "  gpu-memory-utilization: ${GPU_MEM_UTIL}  (shared=${SHARED_GPU:-0})"
echo "  max-model-len:         ${MAX_MODEL_LEN}"
echo "  served-model-name:     ${SERVED_NAME}"
echo "  dtype:                 bfloat16  (required for Granite 4.x hybrid arch)"

exec vllm serve "${MODEL}" \
  --port "${PORT}" \
  --tensor-parallel-size "${TENSOR_PARALLEL}" \
  --gpu-memory-utilization "${GPU_MEM_UTIL}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --served-model-name "${SERVED_NAME}" \
  --trust-remote-code \
  --dtype bfloat16 \
  --enforce-eager