#!/bin/bash
set -euo pipefail

# ═══════════════════════════════════════════════════════════════════════════════
# Nemotron-3.5-Bolt-E4B-Q4_K_M
# ═══════════════════════════════════════════════════════════════════════════════
# Architecture: NVIDIA Nemotron 3.5 Bolt (E4B MoE variant), Q4_K_M quantization
# Strengths:    Coding, tool-calling, structured output, instruction following
# Context:      64k native (65536 tokens) — from GGUF gemma4.context_length
# Memory:       ~5.8 GiB model + ~2 GiB KV cache (q8_0 @ 64k) ≈ 8 GiB total
# ═══════════════════════════════════════════════════════════════════════════════
# OPTIMIZATION NOTES (M4 MacBook Air 16GB):
#   - Batch 2048/512 — same Metal-optimal settings as Gemma
#   - q8_0 KV — safe on Q4_K_M quant (already lossy; KV accuracy helps)
#   - Temp 0.1 — coding models benefit from near-deterministic output
#   - Repeat penalty 1.05 — lighter than general chat (code repeats patterns)
#   - Jinja enabled — proper Nemotron chat template for tool-calling
# ═══════════════════════════════════════════════════════════════════════════════

LLAMA_SERVER="${HOME}/Local_AI/llama.cpp/build/bin/llama-server"

MODEL="${HOME}/Local_AI/models/Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf"
MODEL_NAME="${MODEL_NAME:-Nemotron-3.5-Bolt-E4B-Q4_K_M}"

# ── Server ──
HOST=127.0.0.1
PORT=8080

# ── Performance (measured optimal on M4/16GB) ──
CONTEXT=65536           # 64k — full native context (GGUF gemma4.context_length)
THREADS=6               # P-cores only
BATCH=2048              # Logical batch — Metal optimal
UBATCH=512              # Physical batch — Metal sweet spot
PARALLEL=1              # Single slot
GPU_LAYERS=99           # Full GPU offload
FLASH_ATTN=on           # Metal acceleration
MLOCK="mmap+mlock"      # Prevent swap

# ── KV Cache ──
KV_TYPE_K=q8_0          # Save memory — especially important at Q4_K_M quant
KV_TYPE_V=q8_0          # KV accuracy compensates for lower model quant

# ── Sampling (coding-optimised: near-deterministic) ──
TEMP=0.1                # Very low — coding needs precision
TOP_P=0.90              # Tight nucleus
TOP_K=40                # Standard cap
MIN_P=0.05              # Suppress noise
REPEAT_PENALTY=1.05     # Gentle — code naturally has repetitive patterns

# ── Server features ──
CACHE_REUSE=256          # KV cache reuse for similar prompts
TIMEOUT=600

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
    --metrics \
    --jinja \
    "$@"
