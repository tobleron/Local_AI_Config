#!/bin/bash
set -euo pipefail

# ═══════════════════════════════════════════════════════════════════════════════
# Spark-X2.6-4B-Uncensored — 128K / q8_0 KV (higher fidelity, stock llama.cpp)
# ═══════════════════════════════════════════════════════════════════════════════
# GGUF:        Spark-X2.6-4B-uncensored.Q4_K_M.gguf (2.48 GiB)
# Architecture: spark2_5, 4B params, native ctx 1,048,576
# REQUIRES:    stock llama.cpp
#
# MEASURED: q8_0 loads + generates at 128K (~5.11 GiB). Higher KV fidelity than
#   q4_0; 256K loads but gen fails with q8_0. ~325 tok/s PP, ~34 tok/s TG.
# ═══════════════════════════════════════════════════════════════════════════════

LLAMA_SERVER="${HOME}/Local_AI/llama.cpp/build/bin/llama-server"

MODEL="${HOME}/Local_AI/models/Spark-X2.6-4B-uncensored.Q4_K_M.gguf"
MODEL_NAME="${MODEL_NAME:-Spark-X2.6-4B-128K-Q8}"

HOST=127.0.0.1
PORT="${PORT:-8080}"

CONTEXT="${CONTEXT:-131072}"     # 128K — verified gen with q8_0 KV (~5.11 GiB)
THREADS=4
BATCH=2048
UBATCH=512
PARALLEL=1
GPU_LAYERS=99
FLASH_ATTN=on
MLOCK="mmap+mlock"

KV_TYPE_K="${KV_TYPE_K:-q8_0}"
KV_TYPE_V="${KV_TYPE_V:-q8_0}"

TEMP=1.0
TOP_P=0.95
TOP_K=20
MIN_P=0.05
REPEAT_PENALTY=1.0

# reasoning-budget 2048 + answer; 4096 could truncate long answers.
MAX_TOKENS="${MAX_TOKENS:-8192}"
REASONING_EFFORT="high"
REASONING_BUDGET=2048

TIMEOUT=600

log() { echo "[$(date '+%H:%M:%S')] $*"; }

if [[ ! -f "$MODEL" ]]; then
    echo "Missing model: $MODEL" >&2
    exit 1
fi

log "Starting $MODEL_NAME at http://$HOST:$PORT"
log "Context: $CONTEXT | Threads: $THREADS | Batch: $BATCH/$UBATCH | GPU: full | FA: on"
log "KV: $KV_TYPE_K/$KV_TYPE_V (q8_0, higher fidelity) | Load: $MLOCK"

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
    -n "$MAX_TOKENS" \
    --reasoning auto \
    --reasoning-effort "$REASONING_EFFORT" \
    --reasoning-budget "$REASONING_BUDGET" \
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
    -to "$TIMEOUT" \
    --metrics \
    --jinja \
    "$@"
