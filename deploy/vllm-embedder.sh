#!/usr/bin/env bash
# Launch vLLM serving IBM Granite embedding model (768-dim vectors).
#
# Usage:
#   ./deploy/vllm-embedder.sh

set -euo pipefail

MODEL="${EMBEDDER_MODEL:-ibm-granite/granite-embedding-107m-multilingual}"
PORT="${EMBEDDER_PORT:-8001}"
MAX_MODEL_LEN="${EMBEDDER_MAX_MODEL_LEN:-512}"
SERVED_NAME="${EMBEDDER_SERVED_NAME:-granite-embedding}"

echo "Launching vLLM embedding server: ${MODEL}"
echo "  port:           ${PORT}"
echo "  max-model-len:  ${MAX_MODEL_LEN}"
echo "  served-name:    ${SERVED_NAME}"

exec vllm serve "${MODEL}" \
  --task embed \
  --port "${PORT}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --served-model-name "${SERVED_NAME}" \
  --trust-remote-code \
  --dtype auto