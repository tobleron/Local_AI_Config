#!/bin/bash
set -euo pipefail

# ═══════════════════════════════════════════════════════════════════════════════
# Granite 4.0 H 350M (Unsloth Q8_K_XL)
# ═══════════════════════════════════════════════════════════════════════════════
# GGUF: granite-4.0-350m-UD-Q8_K_XL.gguf (440 MiB)
# Architecture: granitehybrid - 32 layers, only 4 attention layers
#   (4 KV heads each, head dim 64); 28 layers are SSM/state based.
# Native context: 1,048,576 (granitehybrid.context_length) - no extrapolation.
# KV math: 4 attn layers x 2 x 4 heads x 64 dim = 2048 B/token (q8_0)
#   => ~2 GiB KV at 1M tokens + 0.44 GiB model: fits in 16 GB.
# MEASURED 2026-11-28 (this M4/16GB): speed@short + speed@d131072 + mem@131072 +
#   PPL@c512 + KLD-base + factuality@temp0 measured; KV-quant q8_0 accuracy-neutral.
#   Tiny hybrid KV => 1M native cheap in RAM; full-prefill accuracy@1M + NIH@>=256k
#   not yet verified (see benchmark_scripts/Plan.md [night]); use CTX_SIZE=262144 to be safe.
# ═══════════════════════════════════════════════════════════════════════════════

LLAMA_SERVER="${HOME}/Local_AI/llama.cpp/build/bin/llama-server"

MODEL="${HOME}/Local_AI/models/granite-4.0-350m-UD-Q8_K_XL.gguf"
MODEL_NAME="${MODEL_NAME:-Granite-4.0-H-350M}"

HOST=127.0.0.1
PORT="${PORT:-8080}"

CONTEXT="${CTX_SIZE:-1048576}"  # 1M native; override with CTX_SIZE=262144 if prefill struggles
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

MAX_TOKENS=4096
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
