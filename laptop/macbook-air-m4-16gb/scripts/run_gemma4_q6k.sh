#!/bin/bash
set -euo pipefail

# ═══════════════════════════════════════════════════════════════════════════════
# Gemma-4-E4B-Uncensored-HauhauCS-Aggressive-Q6_K_P
# ═══════════════════════════════════════════════════════════════════════════════
# Architecture: Gemma 4 (E4B variant), 7.52B params, Q6_K quantization
# Strengths:    Chat, reasoning, general-purpose, tool-calling
# Context:      128k native (131072 tokens)
# Memory:       ~5.8 GiB model + ~4 GiB KV cache (q8_0 @ 128k) ≈ 10 GiB total
# ═══════════════════════════════════════════════════════════════════════════════
# OPTIMIZATION NOTES (M4 MacBook Air 16GB):
#   - Batch 2048/512 measured at pp512 = 520 t/s (vs. 75 t/s at b8) — 7x faster
#   - q8_0 KV saves ~2 GiB vs f16 with negligible quality impact at this quant
#   - Flash attention ON — required for Metal acceleration
#   - Threads = 6 (perf cores only) — avoids E-core contention on Metal workload
#   - mmap+mlock — prevents swap, critical on 16GB system
# ═══════════════════════════════════════════════════════════════════════════════

LLAMA_SERVER="${HOME}/Local_AI/llama.cpp/build/bin/llama-server"

MODEL="${HOME}/Local_AI/models/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive-Q6_K_P.gguf"
MODEL_NAME="${MODEL_NAME:-Gemma-4-E4B-Q6_K_P}"

# ── Server ──
HOST=127.0.0.1
PORT=8080

# ── Performance (measured optimal on M4/16GB) ──
CONTEXT=131072          # 128k — full native context
THREADS=6               # P-cores only (avoids E-core contention with Metal)
BATCH=2048              # Logical batch — benchmark-proven 7x faster than b8
UBATCH=512              # Physical batch — Metal sweet spot
PARALLEL=1              # Single slot (16GB RAM constraint)
GPU_LAYERS=99           # Full GPU offload
FLASH_ATTN=on           # Required for Metal acceleration
MLOCK="mmap+mlock"      # Prevent swap — mandatory on 16GB

# ── KV Cache ──
KV_TYPE_K=q8_0          # Saves ~2 GiB vs f16, negligible quality loss at Q6_K
KV_TYPE_V=q8_0

# ── Sampling (factuality-first: low temp, tight nucleus) ──
TEMP=0.15               # Low temp — prioritise most-likely tokens (factuality)
TOP_P=0.90              # Nucleus sampling — cut unlikely tail
TOP_K=40                # Reasonable diversity cap
MIN_P=0.05              # Floor probability — suppress nonsense tokens
REPEAT_PENALTY=1.1      # Mild repetition suppression

# ── Server features ──
CACHE_REUSE=256          # Reuse KV cache for similar prompts (token threshold)
TIMEOUT=600              # 10-min request timeout

log() { echo "[$(date '+%H:%M:%S')] $*"; }

log "Starting $MODEL_NAME web server at http://$HOST:$PORT"
log "Context: ${CONTEXT} | Threads: $THREADS | Batch: $BATCH/$UBATCH | GPU: full | FA: on"
log "KV cache: $KV_TYPE_K/$KV_TYPE_V | MLock: on"
log "Sampling: temp=$TEMP top-p=$TOP_P top-k=$TOP_K min-p=$MIN_P repeat=$REPEAT_PENALTY"

exec "$LLAMA_SERVER" \
    -m "$MODEL" \
    --alias "$MODEL_NAME" \
    --host "$HOST" \
    --port "$PORT" \
    -c "$CONTEXT" \
    -t "$THREADS" \
    -b "$BATCH" \
    -ub "$UBATCH" \
    -np "$PARALLEL" \
    -ngl "$GPU_LAYERS" \
    -fa "$FLASH_ATTN" \
    -ctk "$KV_TYPE_K" \
    -ctv "$KV_TYPE_V" \
    -lm "$MLOCK" \
    --temp "$TEMP" \
    --top-p "$TOP_P" \
    --top-k "$TOP_K" \
    --min-p "$MIN_P" \
    --repeat-penalty "$REPEAT_PENALTY" \
    --cache-reuse "$CACHE_REUSE" \
    -to "$TIMEOUT" \
    -n 8196 \
    --metrics \
    --jinja \
    "$@"
