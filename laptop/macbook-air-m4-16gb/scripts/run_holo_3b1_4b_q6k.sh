#!/bin/bash
set -euo pipefail

# ═══════════════════════════════════════════════════════════════════════════════
# Holo 3.1 4B Q6_K (multimodal, Qwen3.6/3.5 merge)
# ═══════════════════════════════════════════════════════════════════════════════
# GGUF: Holo-3.1-4B.Q6_K.gguf (3.8 GiB)
# Architecture: qwen35, 32 blocks, 16 attention heads / 4 KV heads, key/value 256
# Native context: 262,144 tokens (qwen35.context_length in GGUF) - no extrapolation
# Tags: multimodal, image-text-to-text, agents. Text-only here: mmproj not copied.
#   Optional later: download Holo-3.1-4B.mmproj-f16.gguf and add --mmproj <path>.
#
# MEASURED 2026-11-28 (this M4/16GB): speed@short + mem@131072 + PPL@c512 + KLD-base +
#   KV-quant(f16/q8_0/q4_0 accuracy) + FA on/off measured; q8_0 KV accuracy-neutral.
#   speed@256k + NIH@256k + accuracy@256k = [night]; memory est ~3.8 GiB + small hybrid KV.
# A FULL 256k prefill may still OOM on 16 GB (same as Qwythos): if it does,
# set CONTEXT=131072. mmap (no mlock) is used to avoid swap-lock freeze.
# ═══════════════════════════════════════════════════════════════════════════════

LLAMA_SERVER="${HOME}/Local_AI/llama.cpp/build/bin/llama-server"

MODEL="${HOME}/Local_AI/models/Holo-3.1-4B.Q6_K.gguf"
MODEL_NAME="${MODEL_NAME:-Holo-3.1-4B-Q6_K}"

HOST=127.0.0.1
PORT="${PORT:-8080}"

CONTEXT="${CTX_SIZE:-262144}"   # 256k native; override with CTX_SIZE=131072 if prefill OOMs
THREADS=6
BATCH=2048
UBATCH=512
PARALLEL=1
GPU_LAYERS=99
FLASH_ATTN=on
MLOCK="mmap"                    # No mlock at 256k - avoids swap-lock freeze

KV_TYPE_K=q8_0
KV_TYPE_V=q8_0

# GGUF ships Qwen thinking profile: temp 1.0 / top_p 0.95 / top_k 20.
TEMP=1.0
TOP_P=0.95
TOP_K=20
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
log "KV: $KV_TYPE_K/$KV_TYPE_V | mmap (no mlock) | Reasoning: auto | Max output: $MAX_TOKENS"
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
    --reasoning auto \
    --n-predict "$MAX_TOKENS" \
    --no-context-shift \
    -to "$TIMEOUT" \
    --metrics \
    --jinja \
    "$@"
