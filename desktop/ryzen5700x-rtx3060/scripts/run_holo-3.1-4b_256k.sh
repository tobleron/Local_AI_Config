#!/bin/bash
set -euo pipefail

# =============================================================================
# Holo-3.1-4B (Q6_K) - 256K NATIVE GENERALIST
# =============================================================================
#
# Native context is 262144 (256K). The previous profile ran 131072 (128K),
# half of the model's trained window. No YaRN or rope scaling is used; the
# GGUF metadata is used as-is:
#   qwen35.context_length = 262144
#   qwen35.rope.freq_base = 1259902592
#   qwen35.rope.dimension_count = 64 (partial rotary factor 0.25)
#
# Architecture from GGUF:
#   qwen35 hybrid, 32 blocks, full_attention_interval = 4
#   -> 8 KV-bearing full-attention layers
#   4 KV heads x 256 dim -> 32 KiB/token with f16 KV
#   f16 KV at 256K = 8.00 GiB
#   q8_0 KV at 256K = 4.25 GiB
#   q4_0 KV at 256K = 2.25 GiB
#   f16 mmproj = 0.8 GiB
#
# Why q8_0 KV:
#   f16 KV at 256K is 8 GiB. With ~3.8 GiB of weights that is already about
#   11.8 GiB before compute buffers, so it does not fit on the 12 GiB card.
#   q8_0 keeps the full native window at about 4.25 GiB, total about 9.3-9.8
#   GiB, with roughly 2.5 GiB of headroom. It is also near-lossless. q4_0
#   would save another 2 GiB but risks long-context retrieval quality.
#
# Sampling is the model's own generation_config.json / GGUF metadata:
#   temp 1.0 / top_p 0.95 / top_k 20
#   no min_p, no presence penalty, no repetition penalty, no fixed seed
# The previous Qwopus-style 0.7 / 0.80 / 0.05 profile was not the author's.
#
# Thinking:
#   The embedded Qwen3.5 template defaults to thinking ON. This profile keeps
#   the fast generalist default of --reasoning off; set REASONING=on to use the
#   template default.
#
# --cache-reuse is deliberately absent: hybrid SSM context cannot reuse
# prefixes, so the flag is a no-op for this architecture.
# =============================================================================

MODEL_PATH="${MODEL_PATH:-${HOME}/AI/models/Holo-3.1-4B.Q6_K.gguf}"
MODEL_NAME="${MODEL_NAME:-Holo-3.1-4B.Q6_K}"
MMPROJ_PATH="${MMPROJ_PATH:-${HOME}/AI/models/Holo-3.1-4B.mmproj-f16.gguf}"
PORT="${PORT:-8080}"
CTX_SIZE="${CTX_SIZE:-262144}"
THREADS="${THREADS:-8}"
TB_THREADS="${TB_THREADS:-16}"
BATCH_SIZE="${BATCH_SIZE:-4096}"
UBATCH_SIZE="${UBATCH_SIZE:-2048}"
KV_CACHE_TYPE="${KV_CACHE_TYPE:-q8_0}"
GPU_LAYERS="${GPU_LAYERS:-all}"
LOAD_MODE="${LOAD_MODE:-mmap}"
CACHE_RAM="${CACHE_RAM:-2048}"
MAX_TOKENS="${MAX_TOKENS:-16384}"

# Embedded Holo template by default.
CHAT_TEMPLATE="${CHAT_TEMPLATE:-}"

REASONING="${REASONING:-off}"
if [[ "$REASONING" == "on" ]]; then
  REASONING_ARGS=(--reasoning on)
  MODE_LABEL="THINKING"
else
  REASONING_ARGS=(--reasoning off)
  MODE_LABEL="NON-THINKING"
fi

# Agentic tuning (benchmark sweep 2026-11-24): card presets + Qwopus generalist
# anti-loop profile (min_p 0.05, presence 1.0, repeat 1.0).
TEMP="${TEMP:-1.0}"
TOP_P="${TOP_P:-0.95}"
TOP_K="${TOP_K:-20}"
MIN_P="${MIN_P:-0.05}"
PRESENCE_PENALTY="${PRESENCE_PENALTY:-1.0}"
REPEAT_PENALTY="${REPEAT_PENALTY:-1.0}"
REPEAT_LAST_N="${REPEAT_LAST_N:-64}"
FREQUENCY_PENALTY="${FREQUENCY_PENALTY:-0.0}"
SEED="${SEED:-}"

LLAMA_BIN="${LLAMA_BIN:-${HOME}/AI/engines/llama.cpp/build/bin/llama-server}"

export LD_LIBRARY_PATH="${HOME}/AI/engines/llama.cpp/build/bin:/usr/local/cuda-13.1/lib64:${LD_LIBRARY_PATH:-}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.1}"

if [[ ! -f "$MODEL_PATH" ]]; then
  echo "Missing model: $MODEL_PATH" >&2
  exit 1
fi

TEMPLATE_ARGS=(--jinja)
if [[ -n "$CHAT_TEMPLATE" ]]; then
  if [[ ! -f "$CHAT_TEMPLATE" ]]; then
    echo "Missing chat template: $CHAT_TEMPLATE" >&2
    exit 1
  fi
  TEMPLATE_ARGS+=(--chat-template-file "$CHAT_TEMPLATE")
fi

MMPROJ_ARGS=()
if [[ -n "$MMPROJ_PATH" ]]; then
  if [[ ! -f "$MMPROJ_PATH" ]]; then
    echo "Missing mmproj: $MMPROJ_PATH" >&2
    exit 1
  fi
  MMPROJ_ARGS+=(--mmproj "$MMPROJ_PATH")
fi

SEED_ARGS=()
if [[ -n "$SEED" ]]; then
  SEED_ARGS+=(--seed "$SEED")
fi

echo "Starting Holo-3.1-4B - $((CTX_SIZE / 1024))K NATIVE - ${MODE_LABEL}"
echo "Context: ${CTX_SIZE} | KV:${KV_CACHE_TYPE} | GPU layers:${GPU_LAYERS} | Threads: ${THREADS}/${TB_THREADS} | Batch:${BATCH_SIZE}/${UBATCH_SIZE} | Output cap:${MAX_TOKENS} | Load:${LOAD_MODE}"
echo "Sampling: temp=${TEMP} top_p=${TOP_P} top_k=${TOP_K} min_p=${MIN_P} presence=${PRESENCE_PENALTY} repeat=${REPEAT_PENALTY} (last_n=${REPEAT_LAST_N}) freq=${FREQUENCY_PENALTY}"
echo "Template: ${CHAT_TEMPLATE:-<embedded in GGUF>}"
echo "MMProj: ${MMPROJ_PATH:-<none>}"

"$LLAMA_BIN" \
  -m "$MODEL_PATH" \
  --alias "$MODEL_NAME" \
  -c "$CTX_SIZE" \
  -t "$THREADS" \
  -tb "$TB_THREADS" \
  -b "$BATCH_SIZE" \
  -ub "$UBATCH_SIZE" \
  -ctk "$KV_CACHE_TYPE" \
  -ctv "$KV_CACHE_TYPE" \
  -ngl "$GPU_LAYERS" \
  -fa on \
  -np 1 \
  --cache-ram "$CACHE_RAM" \
  --no-context-shift \
  -lm "$LOAD_MODE" \
  "${TEMPLATE_ARGS[@]}" \
  "${MMPROJ_ARGS[@]}" \
  "${REASONING_ARGS[@]}" \
  --reasoning-format auto \
  --n-predict "$MAX_TOKENS" \
  --temp "$TEMP" \
  --top-p "$TOP_P" \
  --top-k "$TOP_K" \
  --min-p "$MIN_P" \
  --repeat-penalty "$REPEAT_PENALTY" \
  --repeat-last-n "$REPEAT_LAST_N" \
  --presence-penalty "$PRESENCE_PENALTY" \
  --frequency-penalty "$FREQUENCY_PENALTY" \
  "${SEED_ARGS[@]}" \
  --timeout 1800 \
  --host "${HOST:-127.0.0.1}" \
  --port "$PORT"
