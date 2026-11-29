#!/usr/bin/env bash
# Launch BOTH the Granite LLM and the Granite embedder on a SINGLE GPU.
# Designed for 40GB VRAM GPUs (A100-40GB, A6000, etc.).
#
# Memory budget (40GB total):
#   LLM (Granite 4.2-8b, bf16):    65% = ~26GB  (model ~16GB + KV cache ~8GB + overhead ~2GB)
#   Embedder (107m, bf16):          15% = ~6GB   (model ~0.5GB + KV + buffers)
#   CUDA context + system:          20% = ~8GB
#
# Usage:
#   ./deploy/vllm-single-gpu.sh                 # launches both, waits
#   CUDA_VISIBLE_DEVICES=0 ./deploy/vllm-single-gpu.sh
#
# Stops both servers on Ctrl+C or terminal close.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LLM_LOG="/tmp/vllm-llm.log"
EMBEDDER_LOG="/tmp/vllm-embedder.log"
PIDS=()

cleanup() {
  echo ""
  echo "Shutting down vLLM servers..."
  for pid in "${PIDS[@]:-}"; do
    if kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
    fi
  done
  wait 2>/dev/null || true
  echo "Stopped."
}
trap cleanup EXIT INT TERM

echo "=== Launching Granite LLM on port 8000 (65% GPU memory) ==="
SHARED_GPU=1 PORT=8000 bash "${SCRIPT_DIR}/vllm-llm.sh" > "${LLM_LOG}" 2>&1 &
PIDS+=("$!")
echo "  PID: $!, log: ${LLM_LOG}"

echo "=== Launching Granite embedder on port 8001 (15% GPU memory) ==="
SHARED_GPU=1 EMBEDDER_PORT=8001 bash "${SCRIPT_DIR}/vllm-embedder.sh" > "${EMBEDDER_LOG}" 2>&1 &
PIDS+=("$!")
echo "  PID: $!, log: ${EMBEDDER_LOG}"

echo ""
echo "Both servers launching. Waiting for startup (check logs with):"
echo "  tail -f ${LLM_LOG}"
echo "  tail -f ${EMBEDDER_LOG}"
echo ""
echo "Health checks:"
echo "  curl http://localhost:8000/v1/models    # LLM"
echo "  curl http://localhost:8001/v1/models    # embedder"
echo ""
echo "Press Ctrl+C to stop both."

# Wait for both processes; if either dies, exit
wait