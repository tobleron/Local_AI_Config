#!/bin/bash
set -euo pipefail

# =============================================================================
# Qwen3.8-27B NEO-CODER-MAX (DavidAU TurboFCFusion) - 256K PROFILE
# =============================================================================
#
# Added by benchmark sweep (2026-11-24, RTX 3060 12 GB, llama.cpp b12109).
# Same model as run_qwen3.8-27b_neocoder_128k.sh with a 256K context window.
#
# Benchmark results used for this profile:
#   - llama-bench (t=4, -b 1024): pp512 337.72 t/s, tg32 4.27 t/s
#   - Live 256K server: generation ~3.2-3.6 t/s at full 262,144 ctx
#   - Factual accuracy: 24/24 on the /tmp/opencode/factcheck_qwen38.py harness
#   - Repetition: 0 loops in loop-prone prompts at the settings below
#     (repetition occurs at temp < 0.6 / top_p < 0.8 / presence 0 - see
#     /tmp/opencode/repsweep_qwen38*.py and docs/QWEN38_27B_256K_BENCHMARKS.md)
#
# Recipe notes (from the live-server OOM ladder):
#   - -c 262144 with the 128K recipe OOMs; the working recipe is below.
#   - --fit on lets llama.cpp auto-offload the DeltaNet layers that do not
#     fit at 262144 (measured: server up, n_ctx_slot=262144, ~11.0 GiB VRAM).
#   - -lm none, -b 512, -ub 128, KV q4_0.
#   - --fit on (no -ngl): llama.cpp picks the offload that fits at 262144.
#     With -ngl set explicitly, --fit aborts (llama.cpp rule), so the script
#     intentionally omits -ngl.
# =============================================================================

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_BIN="${LLAMA_BIN:-$BASE_DIR/engines/llama.cpp/build/bin/llama-server}"

MODEL_PATH="${MODEL_PATH:-$BASE_DIR/models/Qwen3.8-27B-TurboFCFusion-735-882-Here-Uncen-NEO-CODER-MAX-MTP-Q4_K_M.gguf}"
MODEL_NAME="${MODEL_NAME:-Qwen3.8-27B-NEO-CODER-MAX}"

HOST="${HOST:-127.0.0.1}"   # set HOST=0.0.0.0 to serve the LAN, and firewall it
PORT="${PORT:-8080}"

CTX_SIZE="${CTX_SIZE:-262144}"

KV_CACHE_TYPE="${KV_CACHE_TYPE:-q4_0}"

# Benchmarked threading (llama-bench t=4 peak; t=16/8 slightly slower)
THREADS="${THREADS:-4}"
TB_THREADS="${TB_THREADS:-16}"

BATCH_SIZE="${BATCH_SIZE:-512}"
UBATCH_SIZE="${UBATCH_SIZE:-128}"
LOAD_MODE="${LOAD_MODE:-none}"

THINKING="${THINKING:-0}"
REASONING_EFFORT="${REASONING_EFFORT:-medium}"
N_PREDICT="${N_PREDICT:-16384}"
SEED="${SEED:-}"
CHAT_TEMPLATE="${CHAT_TEMPLATE:-}"

# Benchmark-derived sampling (agentic + agentic-tool-calling)
if [[ "$THINKING" == "1" ]]; then
  MODE_LABEL="THINKING"
  TEMP="${TEMP:-0.95}"
  TOP_P="${TOP_P:-0.95}"
  TOP_K="${TOP_K:-20}"
  MIN_P="${MIN_P:-0.05}"
  PRESENCE_PENALTY="${PRESENCE_PENALTY:-0.0}"
  REPEAT_PENALTY="${REPEAT_PENALTY:-1.0}"
  REASONING_MODE="on"
else
  MODE_LABEL="INSTRUCT"
  TEMP="${TEMP:-0.6}"
  TOP_P="${TOP_P:-0.95}"
  TOP_K="${TOP_K:-20}"
  MIN_P="${MIN_P:-0.05}"
  PRESENCE_PENALTY="${PRESENCE_PENALTY:-1.0}"
  REPEAT_PENALTY="${REPEAT_PENALTY:-1.0}"
  REASONING_MODE="off"
fi
REPEAT_LAST_N="${REPEAT_LAST_N:-64}"
FREQUENCY_PENALTY="${FREQUENCY_PENALTY:-0.0}"

if [[ ! -x "$LLAMA_BIN" && "$LLAMA_BIN" != "/bin/echo" ]]; then
  echo "llama-server not found or not executable: $LLAMA_BIN" >&2
  exit 1
fi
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

SEED_ARGS=()
if [[ -n "$SEED" ]]; then
  SEED_ARGS+=(--seed "$SEED")
fi

REASONING_ARGS=(--reasoning "$REASONING_MODE" --reasoning-format auto)
if [[ "$THINKING" == "1" ]]; then
  REASONING_ARGS+=(--reasoning-effort "$REASONING_EFFORT")
fi

echo "============================================================================="
echo " Starting Qwen3.8-27B NEO-CODER-MAX 256K - ${MODE_LABEL}"
echo " Context: ${CTX_SIZE} | KV:${KV_CACHE_TYPE} | Threads: ${THREADS} gen / ${TB_THREADS} batch | Load:${LOAD_MODE}"
echo " Sampling: temp=${TEMP} top_p=${TOP_P} top_k=${TOP_K} min_p=${MIN_P} presence=${PRESENCE_PENALTY} repeat=${REPEAT_PENALTY}"
if [[ "$THINKING" == "1" ]]; then
  echo " Reasoning: on (effort=${REASONING_EFFORT})"
else
  echo " Reasoning: off"
fi
echo "============================================================================="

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
  -lm "$LOAD_MODE" \
  -fit on \
  -fa on \
  -np 1 \
  --no-context-shift \
  "${TEMPLATE_ARGS[@]}" \
  "${REASONING_ARGS[@]}" \
  "${SEED_ARGS[@]}" \
  --n-predict "$N_PREDICT" \
  --temp "$TEMP" \
  --top-p "$TOP_P" \
  --top-k "$TOP_K" \
  --min-p "$MIN_P" \
  --repeat-penalty "$REPEAT_PENALTY" \
  --repeat-last-n "$REPEAT_LAST_N" \
  --presence-penalty "$PRESENCE_PENALTY" \
  --frequency-penalty "$FREQUENCY_PENALTY" \
  --timeout 1800 \
  --host "$HOST" \
  --port "$PORT"
