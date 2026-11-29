#!/usr/bin/env bash
# Launch vLLM serving IBM Granite embedding model (768-dim vectors).
#
# In shared-GPU mode (SHARED_GPU=1), caps memory at 15% to coexist with the LLM
# on the same 40GB GPU. The embedder is tiny (107M params, ~0.5GB) so 6GB is
# plenty for the model + KV cache + activation buffers.
#
# Usage:
#   ./deploy/vllm-embedder.sh                  # standalone GPU
#   SHARED_GPU=1 ./deploy/vllm-embedder.sh    # shared with LLM on same GPU

set -euo pipefail

MODEL="${EMBEDDER_MODEL:-ibm-granite/granite-embedding-107m-multilingual}"
PORT="${EMBEDDER_PORT:-8001}"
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

exec vllm serve "${MODEL}" \
  --runner pooling \
  --port "${PORT}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --served-model-name "${SERVED_NAME}" \
  --gpu-memory-utilization "${GPU_MEM_UTIL}" \
  --trust-remote-code \
  --dtype bfloat16