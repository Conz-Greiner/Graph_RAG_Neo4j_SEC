#!/usr/bin/env bash
# Launch vLLM serving IBM Granite-4.2-8b for LLM (extraction + synthesis).
#
# Includes ALL fixes discovered during debugging:
#   - --tool-call-parser granite + --enable-auto-tool-choice (for instructor function calling)
#   - --dtype bfloat16 (required for Granite 4.x hybrid Mamba-Transformer arch)
#   - --trust-remote-code (for Granite 4.x custom modeling code)
#   - Shared GPU memory budgeting (SHARED_GPU=1 caps at 65%)
#
# Usage:
#   ./deploy/vllm-llm.sh                        # single GPU, standalone (90% VRAM)
#   SHARED_GPU=1 ./deploy/vllm-llm.sh           # single GPU, shared with embedder (65% VRAM)
#   TENSOR_PARALLEL=4 ./deploy/vllm-llm.sh      # 4-GPU tensor parallel
#   TOOL_PARSER=hermes ./deploy/vllm-llm.sh     # fallback if granite parser unsupported

set -euo pipefail

MODEL="${MODEL:-ibm-granite/granite-4.2-8b}"
PORT="${PORT:-8000}"
TENSOR_PARALLEL="${TENSOR_PARALLEL:-1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
SERVED_NAME="${SERVED_NAME:-granite-4.2-8b}"
TOOL_PARSER="${TOOL_PARSER:-granite_toolcall_parser}"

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
echo "  trust-remote-code:       true"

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