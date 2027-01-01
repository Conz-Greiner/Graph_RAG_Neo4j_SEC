#!/usr/bin/env bash
# Run BOTH models on ONE GPU (e.g. an A40 with 46 GB VRAM).
#
# Memory budget for a 46 GB card (fractions are of total VRAM):
#   LLM (8B, bf16 weights ~16 GB + KV cache + activations)   65%  ~30 GB
#   Embedder (125M params — tiny; but vLLM preallocates)      15%  ~7 GB
#   CUDA context, NCCL, OS/display, headroom                  20%  ~9 GB
#
# On a bigger card (A100/H100 80 GB) raise the LLM fraction to ~0.85 and
# drop the embedder to 0.05; on a smaller card (24 GB) the 8B model at 65%
# no longer fits comfortably — use granite dense ~3B or serve on 2 GPUs.
#
# A FIRST run downloads ~16 GB of Granite weights from Hugging Face before
# the LLM passes its health check. The wait budget is STARTUP_TIMEOUT
# seconds (default 1800); pre-fetch with
# `hf download ibm-granite/granite-4.2-8b` to make every later start fast.
#
# The script starts both servers in the background, tails them until their
# /v1/models endpoints answer, and prints the endpoint URLs to wire into
# .env (Python pipeline) and ui/.env (Next.js runtime):
#   OPENAI_BASE_URL=http://localhost:8000/v1   LLM_API_BASE_URL=http://localhost:8000/v1
#   EMBEDDING_BASE_URL=http://localhost:8002/v1 EMBEDDER_API_BASE_URL=http://localhost:8002/v1
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LLM_PORT="${LLM_PORT:-8000}"
EMBEDDER_PORT="${EMBEDDER_PORT:-8002}"
LLM_LOG="$(mktemp -t vllm-llm-XXXX.log)"
EMB_LOG="$(mktemp -t vllm-emb-XXXX.log)"
# Health-check budget in SECONDS. 1800 = 30 min: generous enough for the
# ~16 GB first-run weight download on a mediocre link; warm starts finish
# in ~1-2 min regardless. Override: STARTUP_TIMEOUT=600 ./deploy/vllm-single-gpu.sh
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-1800}"

echo "[single-gpu] starting LLM (port $LLM_PORT) ..."
bash "$HERE/vllm-llm.sh" >"$LLM_LOG" 2>&1 &
LLM_PID=$!

echo "[single-gpu] starting embedder (port $EMBEDDER_PORT) ..."
bash "$HERE/vllm-embedder.sh" >"$EMB_LOG" 2>&1 &
EMB_PID=$!

cleanup() {
  kill "$LLM_PID" "$EMB_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

wait_for() {  # wait_for <name> <port> <logfile> <pid>
  local name="$1" port="$2" log="$3" pid="$4"
  local waited=0
  while (( waited < STARTUP_TIMEOUT )); do
    if curl -sf "http://localhost:$port/v1/models" >/dev/null 2>&1; then
      echo "[single-gpu] $name is up on port $port"
      return 0
    fi
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "[single-gpu] $name process died. Last log lines:" >&2
      tail -n 40 "$log" >&2
      return 1
    fi
    sleep 5
    waited=$(( waited + 5 ))
    if (( waited % 60 == 0 )); then
      echo "[single-gpu] still waiting for $name — ${waited}s elapsed, last log line:"
      tail -n 1 "$log" 2>/dev/null | cut -c1-160 || true
    fi
  done
  echo "[single-gpu] $name did not become healthy within ${STARTUP_TIMEOUT}s. Log: $log" >&2
  echo "[single-gpu] A first run downloads ~16 GB of weights. Retry with a larger" >&2
  echo "[single-gpu] budget (STARTUP_TIMEOUT=3600) or pre-download once with" >&2
  echo "[single-gpu] 'hf download ibm-granite/granite-4.2-8b' — partial downloads resume." >&2
  return 1
}

if wait_for "LLM" "$LLM_PORT" "$LLM_LOG" "$LLM_PID" &&
   wait_for "embedder" "$EMBEDDER_PORT" "$EMB_LOG" "$EMB_PID"; then
  echo ""
  echo "[single-gpu] both endpoints healthy:"
  echo "    LLM:       http://localhost:$LLM_PORT/v1"
  echo "    Embedder:   http://localhost:$EMBEDDER_PORT/v1"
  echo ""
  echo "[single-gpu] logs: $LLM_LOG , $EMB_LOG  (Ctrl-C stops both servers)"
  wait
else
  exit 1
fi
