#!/bin/bash
set -euo pipefail

# =============================================================================
# Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0 - 256K PROFILE
# =============================================================================
#
# Engine: llama.cpp-prism (PrismML fork). PTQ1_0 (file type 143) needs the
# ternary hybrid-attention kernels in that fork; stock llama.cpp rejects it.
#
# Model: AtomicChat compact uncensored build of PrismML Ternary Bonsai 2.5 27B,
# 5,993,834,848 B (5.58 GiB), qwen35 hybrid-attention, 64 blocks (16 full
# attention + 48 Gated-DeltaNet), native 262,144-token context.
#
# 256K memory recipe (measured 2026-12-01 on RTX 3060 12 GB):
#   - q4_0 K/V cache is mandatory: f16 KV is ~16 GiB at 262,144 tokens
#     (64 KiB/token), which cannot fit beside the 5.58 GiB weights.
#   - q4_0 KV = ~4.5 GiB; all 64 layers on GPU; total ~11.2 GiB with
#     -b 2048 -ub 1024.  -ub 512 uses ~10.8 GiB and is ~3% slower prefill.
#   - q4_1/q5_1 KV do not fit at 256K (q4_1 K + q4_0 V fits at 11.8 GiB but
#     leaves only ~400 MiB and has no mean-centering support).
#   - --kv-mean-center applies PrismML's per-channel K-cache bias. It removes
#     the nonzero per-channel K mean before symmetric q4_0 quantization and is
#     free at decode time. The shipped bias was calibrated on this model with
#     -ctk q4_0 (rotation active), matching inference.
#
# Measured (b=2048, ub=1024, q4_0 KV + bias, 262,144 ctx):
#   VRAM 11,200 MiB / 12,288; prompt ~592 t/s at 8K; generation ~47 t/s.
#   Full 256K needle check and repetition/factual checks: see
#   docs/models/Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0/benchmarks.md
#
# Sampling (PrismML model card):
#   Thinking (default): temp 1.0 / top_p 0.95 / top_k 20 / min_p 0.0
#                       presence 0.0 / repeat 1.0
#   Instruct (THINKING=0): temp 0.7 / top_p 0.80 / top_k 20 / min_p 0.0
#                          presence 1.5 / repeat 1.0
# The model defaults to xhigh reasoning; medium is the documented balance for
# shorter responses. Set REASONING_EFFORT=xhigh to restore the default.
# =============================================================================

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

MODEL_NAME="${MODEL_NAME:-Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0}"
MODEL_PATH="${MODEL_PATH:-$BASE_DIR/models/Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0.gguf}"
KV_BIAS="${KV_BIAS:-$BASE_DIR/models/Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0-kv-bias.gguf}"

PORT="${PORT:-8080}"
HOST="${HOST:-127.0.0.1}"   # set HOST=0.0.0.0 to serve the LAN, and firewall it

CTX_SIZE="${CTX_SIZE:-262144}"
THREADS="${THREADS:-4}"
TB_THREADS="${TB_THREADS:-16}"
BATCH_SIZE="${BATCH_SIZE:-2048}"
UBATCH_SIZE="${UBATCH_SIZE:-1024}"
KV_CACHE_TYPE="${KV_CACHE_TYPE:-q4_0}"
GPU_LAYERS="${GPU_LAYERS:-99}"
LOAD_MODE="${LOAD_MODE:-none}"
CACHE_RAM="${CACHE_RAM:-16384}"
MAX_TOKENS="${MAX_TOKENS:-16384}"

THINKING="${THINKING:-1}"
REASONING_EFFORT="${REASONING_EFFORT:-medium}"
# Only these reasoning_effort values may reach the template; anything else in a
# request (e.g. client-sent "high") is replaced by REASONING_EFFORT_FALLBACK
# instead of raising a Jinja 500. Template accepts xhigh/medium/low only.
REASONING_EFFORT_ALLOW="${REASONING_EFFORT_ALLOW:-xhigh,medium,low}"
REASONING_EFFORT_FALLBACK="${REASONING_EFFORT_FALLBACK:-medium}"
# Bounded reasoning: cap thinking tokens; total --n-predict stays MAX_TOKENS,
# so a runaway/over-long thinking trace cannot starve the answer budget.
# -1 = unrestricted, 0 = no thinking, N>0 = thinking token budget.
REASONING_BUDGET="${REASONING_BUDGET:-4096}"
REASONING_BUDGET_MESSAGE="${REASONING_BUDGET_MESSAGE:-OK, I've thought long enough. Let's answer.}"
# Prism-only safety net for rec #5: with thinking on, raise a too-small client
# output cap (n_predict/max_tokens/max_completion_tokens) to this floor so a
# request cannot end inside the thinking block with no answer. Still clamped
# by --n-predict and remaining context. 0 = off.
REASONING_MAX_TOKENS_FLOOR="${REASONING_MAX_TOKENS_FLOOR:-8192}"
CHAT_TEMPLATE="${CHAT_TEMPLATE:-}"
SEED="${SEED:-}"

if [[ "$THINKING" == "1" ]]; then
  MODE_LABEL="THINKING"
  REASONING_MODE="on"
  TEMP="${TEMP:-1.0}"
  TOP_P="${TOP_P:-0.95}"
  TOP_K="${TOP_K:-20}"
  MIN_P="${MIN_P:-0.0}"
  PRESENCE_PENALTY="${PRESENCE_PENALTY:-0.0}"
else
  MODE_LABEL="INSTRUCT"
  REASONING_MODE="off"
  TEMP="${TEMP:-0.7}"
  TOP_P="${TOP_P:-0.80}"
  TOP_K="${TOP_K:-20}"
  MIN_P="${MIN_P:-0.0}"
  PRESENCE_PENALTY="${PRESENCE_PENALTY:-1.5}"
fi
REPEAT_PENALTY="${REPEAT_PENALTY:-1.0}"
REPEAT_LAST_N="${REPEAT_LAST_N:-64}"
FREQUENCY_PENALTY="${FREQUENCY_PENALTY:-0.0}"

LLAMA_BIN="${LLAMA_BIN:-$BASE_DIR/engines/llama.cpp-prism/build/bin/llama-server}"

# PrismML fork libraries live in its own build tree. Nothing in
# engines/llama.cpp is modified; the prism build dir is only prepended so its
# libggml/libllama take precedence for this model.
export LD_LIBRARY_PATH="$BASE_DIR/engines/llama.cpp-prism/build/bin:/usr/local/cuda-13.1/lib64:${LD_LIBRARY_PATH:-}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.1}"

if [[ ! -f "$MODEL_PATH" ]]; then
  echo "Missing model: $MODEL_PATH" >&2
  exit 1
fi

if [[ ! -x "$LLAMA_BIN" && "$LLAMA_BIN" != "/bin/echo" ]]; then
  echo "Missing engine binary: $LLAMA_BIN" >&2
  echo "  (expects engines/llama.cpp-prism/build/bin/llama-server)" >&2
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

SEED_ARGS=()
if [[ -n "$SEED" ]]; then
  SEED_ARGS+=(--seed "$SEED")
fi

KV_BIAS_ARGS=()
if [[ -f "$KV_BIAS" ]]; then
  KV_BIAS_ARGS=(--kv-mean-center "$KV_BIAS")
else
  echo "WARN: KV mean-centering bias not found: $KV_BIAS" >&2
  echo "      q4_0 KV still works; quality is slightly lower without the bias." >&2
fi

echo "Starting Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0 - 256K ${MODE_LABEL}"
echo "Context: ${CTX_SIZE} | KV:${KV_CACHE_TYPE} | bias:$( [[ ${#KV_BIAS_ARGS[@]} -gt 0 ]] && basename "$KV_BIAS" || echo none ) | GPU layers:${GPU_LAYERS}"
echo "Threads: ${THREADS}/${TB_THREADS} | Batch:${BATCH_SIZE}/${UBATCH_SIZE} | Load:${LOAD_MODE} | Output cap:${MAX_TOKENS}"
echo "Sampling: temp=${TEMP} top_p=${TOP_P} top_k=${TOP_K} min_p=${MIN_P} presence=${PRESENCE_PENALTY} repeat=${REPEAT_PENALTY} (last_n=${REPEAT_LAST_N}) freq=${FREQUENCY_PENALTY}"
echo "Reasoning: ${REASONING_MODE} (effort=${REASONING_EFFORT}) | Template: ${CHAT_TEMPLATE:-<embedded in GGUF>}"

exec "$LLAMA_BIN" \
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
  -lm "$LOAD_MODE" \
  -fa on \
  -np 1 \
  --cache-ram "$CACHE_RAM" \
  --no-context-shift \
  "${TEMPLATE_ARGS[@]}" \
  "${KV_BIAS_ARGS[@]}" \
  --reasoning "$REASONING_MODE" \
  --reasoning-effort "$REASONING_EFFORT" \
  --reasoning-effort-allow "$REASONING_EFFORT_ALLOW" \
  --reasoning-effort-fallback "$REASONING_EFFORT_FALLBACK" \
  --reasoning-budget "$REASONING_BUDGET" \
  --reasoning-budget-message "$REASONING_BUDGET_MESSAGE" \
  --reasoning-max-tokens-floor "$REASONING_MAX_TOKENS_FLOOR" \
  --reasoning-format deepseek \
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
  --host "$HOST" \
  --port "$PORT"
