#!/usr/bin/env bash
# Launch BOTH the Granite LLM and embedder on a SINGLE GPU.
# Designed for 40-48GB VRAM GPUs (A40, A100-40GB, A6000).
#
# Memory budget (46GB A40):
#   LLM (Granite 4.2-8b, bf16):    65% = ~30GB
#   Embedder (125m, bf16):          15% = ~7GB
#   CUDA context + system:          20% = ~9GB
#
# Embedder uses port 8002 (NOT 8001 — nginx occupies 8001 on runpod).
#
# Usage:
#   ./deploy/vllm-single-gpu.sh
#   CUDA_VISIBLE_DEVICES=0 ./deploy/vllm-single-gpu.sh

set -euo pipefail

# Pre-flight: verify vLLM is installed
if ! command -v vllm &>/dev/null; then
  echo "ERROR: 'vllm' command not found."
  echo "Install it:  pip install vllm"
  exit 1
fi

echo "vLLM found: $(vllm --version 2>&1 || echo 'version unknown')"
echo ""

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LLM_LOG="/tmp/vllm-llm.log"
EMBEDDER_LOG="/tmp/vllm-embedder.log"

# Clear old logs
: > "$LLM_LOG"
: > "$EMBEDDER_LOG"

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
SHARED_GPU=1 PORT=8000 bash "${SCRIPT_DIR}/vllm-llm.sh" >> "${LLM_LOG}" 2>&1 &
LLM_PID=$!
PIDS+=("$LLM_PID")
echo "  PID: $LLM_PID, log: ${LLM_LOG}"

echo "=== Launching Granite embedder on port 8002 (15% GPU memory) ==="
SHARED_GPU=1 EMBEDDER_PORT=8002 bash "${SCRIPT_DIR}/vllm-embedder.sh" >> "${EMBEDDER_LOG}" 2>&1 &
EMB_PID=$!
PIDS+=("$EMB_PID")
echo "  PID: $EMB_PID, log: ${EMBEDDER_LOG}"

echo ""
echo "Waiting 40 seconds for initial startup..."
sleep 40

# Check if either process died during startup
DEAD=()
kill -0 "$LLM_PID" 2>/dev/null || DEAD+=("LLM")
kill -0 "$EMB_PID" 2>/dev/null || DEAD+=("Embedder")

if [ ${#DEAD[@]} -gt 0 ]; then
  echo ""
  echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
  echo "ERROR: ${DEAD[*]} process(es) died during startup."
  echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
  echo ""
  if [[ " ${DEAD[@]} " =~ " LLM " ]]; then
    echo "=== Last 40 lines of LLM log (${LLM_LOG}) ==="
    tail -40 "$LLM_LOG" 2>/dev/null || echo "(no log)"
    echo ""
  fi
  if [[ " ${DEAD[@]} " =~ " Embedder " ]]; then
    echo "=== Last 40 lines of Embedder log (${EMBEDDER_LOG}) ==="
    tail -40 "$EMBEDDER_LOG" 2>/dev/null || echo "(no log)"
    echo ""
  fi
  echo "Common fixes:"
  echo "  - 'unknown tool call parser' → edit vllm-llm.sh: TOOL_PARSER=hermes"
  echo "  - 'out of memory'           → edit vllm-llm.sh: MAX_MODEL_LEN=4096"
  echo "  - 'model not found'         → verify at https://huggingface.co/ibm-granite"
  echo "  - 'architecture not supported' → pip install --upgrade vllm"
  exit 1
fi

echo ""
echo "Both processes alive after 40s. Model loading..."
echo "(vLLM takes 2-4 min on first run to download + load)"
echo ""
echo "Health checks (in another terminal once 'Application startup complete' appears):"
echo "  curl http://localhost:8000/v1/models    # LLM — should show granite-4.2-8b"
echo "  curl http://localhost:8002/v1/models    # embedder — should show granite-embedding"
echo ""
echo "Tail logs:"
echo "  tail -f ${LLM_LOG}"
echo "  tail -f ${EMBEDDER_LOG}"
echo ""
echo "Press Ctrl+C to stop both servers."

wait