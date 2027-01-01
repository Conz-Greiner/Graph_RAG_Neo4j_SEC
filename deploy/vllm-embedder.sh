#!/usr/bin/env bash
# Serve the embedding model (IBM granite-embedding-125m-english) with vLLM.
#
# Usage:            EMBEDDER_PORT=8002 EMBEDDER_GPU_FRACTION=0.15 ./vllm-embedder.sh  (env vars; no CLI args)
# Requirements:      same as vllm-llm.sh; can share the same physical GPU.
#
# Non-obvious flags (see docs/adr/0004-local-vllm-models.md):
#   --runner pooling
#       vLLM >= 0.10 runs embedding models through the "pooling" runner.
#       The older `--task embed` spelling is deprecated and warns/fails on
#       newer builds — if you are on an older vLLM, replace
#       `--runner pooling` with `--task embed`.
#   --max-model-len 512
#       granite-embedding-125m-english's native context window. Inputs
#       longer than this fail the request; the query side therefore
#       truncates embedding inputs to 1500 characters (~under 512 tokens).
#   --gpu-memory-utilization (NOT --gpu-memory-fraction)
#       vLLM's VRAM cap (0.0-1.0 share of total VRAM). The CLI rejects
#       the "fraction" spelling with "unrecognized arguments" before any
#       weights load.
#
# Port 8002, not 8001: 8001 is reserved by nginx on many GPU boxes.
set -euo pipefail

MODEL_REPO="${EMBEDDER_MODEL_REPO:-ibm-granite/granite-embedding-125m-english}"
SERVED_NAME="${EMBEDDER_SERVED_NAME:-granite-embedding-125m-english}"
PORT="${EMBEDDER_PORT:-8002}"
GPU_FRACTION="${EMBEDDER_GPU_FRACTION:-0.15}"

exec vllm serve "$MODEL_REPO" \
  --served-model-name "$SERVED_NAME" \
  --port "$PORT" \
  --gpu-memory-utilization "$GPU_FRACTION" \
  --runner pooling \
  --max-model-len 512 \
  --disable-log-requests
