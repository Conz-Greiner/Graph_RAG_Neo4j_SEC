#!/usr/bin/env bash
# Launch vLLM serving IBM Granite embedding model (768-dim vectors).
#
# Key flags:
#   --runner pooling (NOT --task embed, removed in vLLM 0.7+)
#   --max-model-len 512 (model's native limit; BERT-based)
#   --served-model-name granite-embedding (MUST match EMBEDDER_MODEL in .env)
#   SHARED_GPU=1 caps memory at 15%
#
# Usage:
#   ./deploy/vllm-embedder.sh                  # standalone (50% VRAM)
#   SHARED_GPU=1 ./deploy/vllm-embedder.sh    # shared with LLM (15% VRAM)

set -euo pipefail

MODEL="${VLLM_EMBEDDER_MODEL:-ibm-granite/granite-embedding-125m-english}"
PORT="${EMBEDDER_PORT:-8002}"
MAX_MODEL_LEN="${EMBEDDER_MAX_MODEL_LEN:-512}"
SERVED_NAME="${EMBEDDER_SERVED_NAME:-granite-embedding}"

if [ "${SHARED_GPU:-0}" = "1" ]; then
  GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.15}"
else
  GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.50}"
fi

echo "Launching vLLM embedding server: ${MODEL}"
echo "  port:              ${PORT}"
echo "  max-model-len:     ${MAX_MODEL_LEN}"
echo "  served-name:       ${SERVED_NAME}"
echo "  gpu-memory-util:   ${GPU_MEM_UTIL}  (shared=${SHARED_GPU:-0})"
echo "  runner:            pooling"
echo "  dtype:             bfloat16"

exec vllm serve "${MODEL}" \
  --runner pooling \
  --port "${PORT}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --served-model-name "${SERVED_NAME}" \
  --gpu-memory-utilization "${GPU_MEM_UTIL}" \
  --trust-remote-code \
  --dtype bfloat16