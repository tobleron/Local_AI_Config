#!/bin/bash
set -euo pipefail

# ═══════════════════════════════════════════════════════════════════════════════
# LFM2.5-8B-A1B Hermes Agentic Coder (DuoNeural G-TAP v3, Q4_K_M)
# ═══════════════════════════════════════════════════════════════════════════════
# GGUF:  LFM2.5-8B-A1B-Hermes-Abliterated-v3-G-TAP-v3-Q4_K_M.gguf (5.16 GB)
# SHA256 verified against HF LFS oid: 47e70f17...c3d95cd98e5b
# Architecture: lfm2moe, 24 layers, 32 experts / 4 active (~1B active params; GGUF expert_count=32)
# Native context: 128,000 tokens (lfm2moe.context_length), rope scaling linear. NOTE ctx=131072 > trained 128000 (tiny extrapolation); prefer CTX_SIZE=128000 for strict accuracy.
#   262,144 also tested working, but that is 2x the trained window (extrapolated).
#   Override with CTX_SIZE=262144 if you want the experimental longer window.
#
# Measured on this M4 / 16 GB (2026-11-26, valid checksum):
#   -t 6 / -tb 6, b2048 / ub512, q8_0 KV, full Metal offload, 128K ctx:
#       generation ~80.6 tok/s, prompt ~171 tok/s
#   256K ctx: generation ~81.4 tok/s, prompt ~205 tok/s, RSS ~6.7 GB
#   -t 10: 78.0 tok/s (slightly worse); f16 KV: 79.1 tok/s (no gain).
#   Clean JSON-only output verified in a short tool-style test.
#   2026-11-28 this-session recheck: PPL@c512(32) ~15.3 + KV(q8_0/q4_0) accuracy-neutral-ish; speed noisy on fanless M4; keep tuned t=6 + own clean measured numbers above.
#
# NOTE: this is an ABLITERATED (refusal-removed) research model. The card's
#   benchmark claims (330 t/s on an RTX 4080 Super, 96% GSM8K, 90% Python AST,
#   100% tool AST) are vendor-reported on tiny samples — not independently
#   verified here. Add your own moderation before any real deployment.
# ═══════════════════════════════════════════════════════════════════════════════

LLAMA_SERVER="${HOME}/Local_AI/llama.cpp/build/bin/llama-server"

MODEL="${HOME}/Local_AI/models/LFM2.5-8B-A1B-Hermes-Abliterated-v3-G-TAP-v3-Q4_K_M.gguf"
MODEL_NAME="${MODEL_NAME:-LFM2.5-8B-A1B-Hermes-GTAPv3}"

HOST=127.0.0.1
PORT="${PORT:-8080}"
CONTEXT="${CTX_SIZE:-131072}"   # 128K native; 262144 also works (extrapolated)
THREADS=6
BATCH=2048
UBATCH=512

log() { echo "[$(date '+%H:%M:%S')] $*"; }

if [[ ! -f "$MODEL" ]]; then
    echo "Missing model: $MODEL" >&2
    exit 1
fi

log "Starting $MODEL_NAME at http://$HOST:$PORT"
log "Context: $CONTEXT | Threads: $THREADS | Batch: $BATCH/$UBATCH | GPU: full (ngl 99)"
log "KV: q8_0 | FA: on | Load: mmap+mlock | Jinja: on"
log "Sampling: temp=0.6 top-p=0.95 top-k=20 min-p=0.05 repeat=1.0"

exec "$LLAMA_SERVER" \
    -m "$MODEL" \
    --alias "$MODEL_NAME" \
    --host "$HOST" \
    --port "$PORT" \
    -c "$CONTEXT" \
    -t "$THREADS" \
    -tb "$THREADS" \
    -b "$BATCH" \
    -ub "$UBATCH" \
    -np 1 \
    -ngl 99 \
    -fa on \
    -ctk q8_0 \
    -ctv q8_0 \
    -lm mmap+mlock \
    --jinja \
    --temp 0.6 \
    --top-p 0.95 \
    --top-k 20 \
    --min-p 0.05 \
    --repeat-penalty 1.0 \
    --metrics \
    -to 600 \
    "$@"
