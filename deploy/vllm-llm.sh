#!/usr/bin/env bash
# Launch vLLM serving IBM Granite-4.2-8b for LLM (extraction + synthesis).
#
# Key flags:
#   --tool-call-parser granite + --enable-auto-tool-choice (for instructor)
#   --dtype bfloat16 (required for Granite 4.x hybrid Mamba-Transformer arch)
#   --trust-remote-code (for Granite 4.x custom modeling code)
#   SHARED_GPU=1 caps memory at 65% for single-GPU shared with embedder
#
# Usage:
#   ./deploy/vllm-llm.sh                        # standalone (90% VRAM)
#   SHARED_GPU=1 ./deploy/vllm-llm.sh           # shared with embedder (65% VRAM)
#   TOOL_PARSER=hermes ./deploy/vllm-llm.sh     # fallback parser

set -euo pipefail

MODEL="${VLLM_LLM_MODEL:-ibm-granite/granite-4.2-8b}"
PORT="${PORT:-8000}"
TENSOR_PARALLEL="${TENSOR_PARALLEL:-1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
SERVED_NAME="${SERVED_NAME:-granite-4.2-8b}"
TOOL_PARSER="${TOOL_PARSER:-granite}"

if [ "${SHARED_GPU:-0}" = "1" ]; then
  GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.65}"
else
  GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"
fi

echo "Launching vLLM serving ${MODEL}"
echo "  port:                    ${PORT}"
echo "  tensor-parallel-size:    ${TENSOR_PARALLEL}"
echo "  gpu-memory-utilization:  ${GPU_MEM_UTIL}  (shared=${SHARED_GPU:-0})"
echo "  max-model-len:           ${MAX_MODEL_LEN}"
echo "  served-model-name:       ${SERVED_NAME}"
echo "  dtype:                   bfloat16"
echo "  tool-call-parser:        ${TOOL_PARSER}"
echo "  enable-auto-tool-choice: true"

exec vllm serve "${MODEL}" \
  --port "${PORT}" \
  --tensor-parallel-size "${TENSOR_PARALLEL}" \
  --gpu-memory-utilization "${GPU_MEM_UTIL}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --served-model-name "${SERVED_NAME}" \
  --trust-remote-code \
  --dtype bfloat16 \
  --enable-auto-tool-choice \
  --tool-call-parser "${TOOL_PARSER}"