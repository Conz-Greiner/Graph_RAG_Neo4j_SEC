#!/usr/bin/env bash
# Serve the LLM (IBM Granite) with vLLM on its own port.
#
# Usage:            LLM_PORT=8000 LLM_GPU_FRACTION=0.65 ./vllm-llm.sh  (env vars; no CLI args)
# Requirements:      a CUDA GPU with enough free VRAM (see deploy/README.md),
#                   `pip install vllm` (>= 0.10), HF access to the model repo.
#
# Non-obvious flags (see docs/adr/0004-local-vllm-models.md):
#   --tool-call-parser granite + --enable-auto-tool-choice
#       Registers Granite's native tool-call syntax with vLLM's OpenAI-
#       compatible server. Without it, any request that trips the tool-call
#       detector returns a 400. Our Python extraction path uses Instructor's
#       MD_JSON mode and the TS runtime uses plain chat — neither sends
#       tools — but the parser must still be registered or vLLM rejects the
#       model at startup when it detects a Granite chat template.
#   --max-model-len 16384
#       Granite's full context is far larger than an A40 can KV-cache at 65%
#       VRAM; demo chunks are ~2k tokens, so 16k is ample headroom.
#   --gpu-memory-utilization (NOT --gpu-memory-fraction)
#       vLLM's VRAM cap (0.0-1.0 share of total VRAM). The CLI rejects
#       the "fraction" spelling with "unrecognized arguments" before any
#       weights load.
#   --disable-log-requests
#       Keeps chunk texts (SEC filings are fine, but logs get huge).
set -euo pipefail

# Flashinfer sampler JIT (deploy/README.md gotcha #8): vLLM's default
# sampler JIT-compiles CUDA kernels at first start ("Building JIT module
# sampling"). In containers without nvcc — or with little host RAM (the
# compile can be RAM-killed) — that build dies and the EngineCore dies
# with it: "RuntimeError: Engine core initialization failed". Default to
# vLLM's torch sampler (no JIT, negligible cost at demo scale); re-enable
# by exporting VLLM_USE_FLASHINFER_SAMPLER=1 before calling this script.
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"

MODEL_REPO="${LLM_MODEL_REPO:-ibm-granite/granite-4.2-8b}"
SERVED_NAME="${LLM_SERVED_NAME:-granite-4.2-8b}"
PORT="${LLM_PORT:-8000}"
GPU_FRACTION="${LLM_GPU_FRACTION:-0.65}"
MAX_LEN="${LLM_MAX_MODEL_LEN:-16384}"

exec vllm serve "$MODEL_REPO" \
  --served-model-name "$SERVED_NAME" \
  --port "$PORT" \
  --gpu-memory-utilization "$GPU_FRACTION" \
  --max-model-len "$MAX_LEN" \
  --tool-call-parser granite \
  --enable-auto-tool-choice \
  --disable-log-requests
