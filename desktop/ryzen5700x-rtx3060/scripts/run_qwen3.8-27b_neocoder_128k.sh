#!/bin/bash
set -euo pipefail

# =============================================================================
# Qwen3.8-27B NEO-CODER-MAX (DavidAU TurboFCFusion) - EMPIRICALLY BENCHMARKED
# =============================================================================
#
# Model: models/Qwen3.8-27B-TurboFCFusion-735-882-Here-Uncen-NEO-CODER-MAX-MTP-Q4_K_M.gguf
# Source: DavidAU/Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-
#         NEO-CODER-MAX-MTP-GGUF
# Base:   Qwen/Qwen3.8-27B
#
# Hardware Benchmarked (server):
#   - CPU: AMD Ryzen 7 5700X (8 cores / 16 threads, 32MB L3)
#   - RAM: 64GB DDR4-3200 dual-channel (55GB available)
#   - GPU: NVIDIA GeForce RTX 3060 12GB (11960 MiB usable VRAM)
#
# Empirical Benchmark Results on this exact hardware (2026-11-23):
#   - Thread Count Sweep:
#       -t 16: 3.61 t/s
#       -t 12: 3.76 t/s
#       -t  8: 3.88 t/s
#       -t  6: 3.96 t/s
#       -t  4: 4.10 t/s  <-- PEAK for DDR4 memory bus saturation!
#       -t  2: 3.52 t/s
#   - Layer Offload Sweep (at -t 4):
#       8 DeltaNet on GPU:  4.09 t/s (10927 MiB VRAM)
#       9 DeltaNet on GPU:  4.17 t/s (11133 MiB VRAM)
#      10 DeltaNet on GPU:  4.25 t/s (11339 MiB VRAM) <-- Optimal for 128K context!
#      14 DeltaNet on GPU:  4.70 t/s (64K context profile)
#      20 DeltaNet on GPU:  5.41 t/s (32K context profile)
#
# -----------------------------------------------------------------------------
# SAMPLING (DavidAU card tool-calling presets + Qwopus agentic profile)
# -----------------------------------------------------------------------------
# Instruct / Non-thinking (default, THINKING=0):
#   temp 0.6 / top_p 0.95 / top_k 20 / min_p 0.05 / presence 1.0 / repeat 1.0
# Thinking (THINKING=1):
#   temp 0.95 / top_p 0.95 / top_k 20 / min_p 0.05 / presence 0.0 / repeat 1.0
#
# Agentic-tuned per the DavidAU tool-calling note (temp 0.6-0.7, rep pen off)
# and the Qwopus generalist anti-loop profile: min_p 0.05 re-enables the
# sampler; presence 1.0 (non-thinking) trims tool-call repeats without the
# 1.5 damage to legitimate repeats in JSON/paths.
#
# =============================================================================

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_BIN="${LLAMA_BIN:-$BASE_DIR/engines/llama.cpp/build/bin/llama-server}"

MODEL_PATH="${MODEL_PATH:-$BASE_DIR/models/Qwen3.8-27B-TurboFCFusion-735-882-Here-Uncen-NEO-CODER-MAX-MTP-Q4_K_M.gguf}"
MODEL_NAME="${MODEL_NAME:-Qwen3.8-27B-NEO-CODER-MAX}"

HOST="${HOST:-127.0.0.1}"   # set HOST=0.0.0.0 to serve the LAN, and firewall it
PORT="${PORT:-8080}"

# Context & Offload Profiles:
#   CTX_PROFILE=128k (default): CTX=131072, 10 DeltaNet on GPU, ~4.25 t/s
#   CTX_PROFILE=64k:            CTX=65536,  14 DeltaNet on GPU, ~4.70 t/s
#                               ^ entry 25 ("Qwen3.8-27B-NEO-CODER-MAX (64K Balanced)");
#                                 chosen so Hermes-agent runs at a >=64K window
#   CTX_PROFILE=32k:            CTX=32768,  20 DeltaNet on GPU, ~5.41 t/s
CTX_PROFILE="${CTX_PROFILE:-128k}"

case "$CTX_PROFILE" in
  32k|32K)
    CTX_SIZE="${CTX_SIZE:-32768}"
    # 20 DeltaNet layers on GPU (0,1,2,4,5,6,8,9,10,13,14,16,17,18,20,21,22,24,25,26), 28 on CPU
    CPU_LAYER_RE='blk\.(28|29|30|32|33|34|36|37|38|40|41|42|44|45|46|48|49|50|52|53|54|56|57|58|60|61|62|64)\..*=CPU'
    PROFILE_DESC="32K Fast Profile (20 DeltaNet on GPU | 28 on CPU | ~5.4 tok/s)"
    ;;
  64k|64K)
    CTX_SIZE="${CTX_SIZE:-65536}"
    # 14 DeltaNet layers on GPU, 34 on CPU
    CPU_LAYER_RE='blk\.(20|21|22|24|25|26|28|29|30|32|33|34|36|37|38|40|41|42|44|45|46|48|49|50|52|53|54|56|57|58|60|61|62|64)\..*=CPU'
    PROFILE_DESC="64K Balanced Profile (14 DeltaNet on GPU | 34 on CPU | ~4.7 tok/s)"
    ;;
  *)
    CTX_SIZE="${CTX_SIZE:-131072}"
    # 10 DeltaNet layers on GPU (0,1,2,4,5,6,8,9,10,13), 38 on CPU (~211 MiB VRAM headroom at 128K)
    CPU_LAYER_RE='blk\.(12|14|16|17|18|20|21|22|24|25|26|28|29|30|32|33|34|36|37|38|40|41|42|44|45|46|48|49|50|52|53|54|56|57|58|60|61|62|64)\..*=CPU'
    PROFILE_DESC="128K Full-Context Profile (10 DeltaNet on GPU | 38 on CPU | ~4.25 tok/s)"
    ;;
esac

KV_CACHE_TYPE="${KV_CACHE_TYPE:-q4_0}"
GPU_LAYERS="${GPU_LAYERS:-99}"

# Benchmarked Optimal Threading:
# 4 threads for token generation saturates DDR4 bus without memory controller queue contention
THREADS="${THREADS:-4}"
# 16 threads for batch prompt evaluation achieves 335+ tok/s
TB_THREADS="${TB_THREADS:-16}"

BATCH_SIZE="${BATCH_SIZE:-1024}"
UBATCH_SIZE="${UBATCH_SIZE:-256}"
LOAD_MODE="${LOAD_MODE:-none}"
CACHE_RAM="${CACHE_RAM:-8192}"

THINKING="${THINKING:-0}"
REASONING_EFFORT="${REASONING_EFFORT:-medium}"
N_PREDICT="${N_PREDICT:-16384}"
SEED="${SEED:-}"
CHAT_TEMPLATE="${CHAT_TEMPLATE:-}"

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
echo " Starting Qwen3.8-27B NEO-CODER-MAX - ${MODE_LABEL}"
echo " Profile: ${PROFILE_DESC}"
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
  -ngl "$GPU_LAYERS" \
  -ot "$CPU_LAYER_RE" \
  -fa on \
  -np 1 \
  -lm "$LOAD_MODE" \
  --cache-ram "$CACHE_RAM" \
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
