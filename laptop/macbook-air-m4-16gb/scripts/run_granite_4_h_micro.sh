#!/bin/bash
set -euo pipefail

# ═══════════════════════════════════════════════════════════════════════════════
# Granite 4.0 H Micro 3.2B (Unsloth Q8_K_XL)
# ═══════════════════════════════════════════════════════════════════════════════
# GGUF: granite-4.0-h-micro-UD-Q8_K_XL.gguf (3.6 GiB)
# Architecture: granitehybrid - 40 layers, only 4 attention layers
#   (8 KV heads each, head dim 64); 36 layers are SSM/state based.
# Native context: 1,048,576 (granitehybrid.context_length) - no extrapolation.
# MEASURED 2026-11-27: -c 1048576 loads but Metal OOMs during warmup/generation
#   (kIOGPUCommandBufferCallbackErrorOutOfMemory), even with no other model loaded.
#   -c 262144 loads and generates cleanly. Use CTX_SIZE=1048576 only experimentally.
#   2026-11-28 this-session recheck: speed@short + speed@d131072 + mem@131072 + PPL@c512 + KLD-base +
#   KV-quant(f16/q8_0/q4_0) + FA on/off + factuality measured on this M4/16GB; q8_0 KV accuracy-neutral;
#   accuracy@1M / NIH@>=256k = [night]; see benchmark_scripts/results/llamacpp-128k.
# KV math: 4 attn layers x 2 x 8 heads x 64 dim = 4096 B/token (q8_0)
#   => ~1 GiB KV at 256k, ~4 GiB at 1M plus compute buffers.
# ═══════════════════════════════════════════════════════════════════════════════

LLAMA_SERVER="${HOME}/Local_AI/llama.cpp/build/bin/llama-server"

MODEL="${HOME}/Local_AI/models/granite-4.0-h-micro-UD-Q8_K_XL.gguf"
MODEL_NAME="${MODEL_NAME:-Granite-4.0-H-Micro}"

HOST=127.0.0.1
PORT="${PORT:-8080}"

CONTEXT="${CTX_SIZE:-262144}"   # 256k: measured safe; 1M native OOMs on this M4/16GB
THREADS=6
BATCH=2048
UBATCH=512
PARALLEL=1
GPU_LAYERS=99
FLASH_ATTN=on
MLOCK="mmap+mlock"

KV_TYPE_K=q8_0
KV_TYPE_V=q8_0

# No official sampling block in the GGUF; conservative general-purpose profile.
TEMP=0.6
TOP_P=0.9
TOP_K=40
MIN_P=0.05
REPEAT_PENALTY=1.0

MAX_TOKENS=8192
TIMEOUT=600

log() { echo "[$(date '+%H:%M:%S')] $*"; }

if [[ ! -f "$MODEL" ]]; then
    echo "Missing model: $MODEL" >&2
    exit 1
fi

log "Starting $MODEL_NAME at http://$HOST:$PORT"
log "Context: $CONTEXT | Threads: $THREADS | Batch: $BATCH/$UBATCH | GPU: full | FA: on"
log "KV: $KV_TYPE_K/$KV_TYPE_V | mmap+mlock | Max output: $MAX_TOKENS"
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
    --n-predict "$MAX_TOKENS" \
    -to "$TIMEOUT" \
    --metrics \
    --jinja \
    "$@"
