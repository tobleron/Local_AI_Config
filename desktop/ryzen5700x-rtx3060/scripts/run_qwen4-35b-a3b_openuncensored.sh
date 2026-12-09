#!/bin/bash
set -euo pipefail

# =============================================================================
# Qwen4-35B-A3B-Uncensored (OpenUncensored, bartowski Q4_K_L GGUF) + VISION
# =============================================================================
# Model:    models/Qwen4-35B-A3B-OpenUncensored/
#             OpenUncensored_Qwen4-35B-A3B-Uncensored-Q4_K_L.gguf   (39.0 GB)
#             mmproj-OpenUncensored_Qwen4-35B-A3B-Uncensored-bf16.gguf (0.9 GB)
# Source:   https://huggingface.co/bartowski/OpenUncensored_Qwen4-35B-A3B-Uncensored-GGUF
# Base:     https://huggingface.co/Qwen/Qwen4-35B-A3B (vision-language, MoE 35B/3B active)
#
# Architecture (from GGUF `qwen4exp`, llama.cpp build 12969+ REQUIRED):
#   - hybrid: 41 blocks; ~30 recurrent (Gated-DeltaNet/SSM) + 11 full-attention
#     (full_attention_interval=4); full-attn layers use QSA-compressed KV (x4)
#   - MoE: 256 experts, 8 active + 1 shared per token
#   - hyper-connections, PLE n-gram embeddings, 1 MTP/nextn layer (NOT used)
#   - native context 1,048,576 tokens; RoPE base 10M; we ship a 256K profile
#   - vision: mmproj bf16 projector, image token 248056, on GPU
#
# ENGINE: needs llama.cpp >= b12969 (pre-tokenizer `qwen4`). The repo's default
#   engines/llama.cpp (b12109) CANNOT load this model ("unknown pre-tokenizer
#   type: 'qwen4'"). This script defaults to the verified build at
#   engines/llama.cpp-qwen4 (b12969, commit 74e7f4465). Override with LLAMA_BIN.
#
# WHY THIS PROFILE (factuality > stability > speed; measured on THIS machine,
# RTX 3060 12GB + Ryzen 7 5700X + 62GB RAM, see docs/QWEN4_35B_A3B_*.md):
#   * bartowski Q4_K_L (imatrix, per-tensor layout); recommended Q4_K_L/Q4_K_M
#   * NOTHING is removed: --mmproj bf16 + --mmproj-offload (vision stays ON)
#   * MTP OFF: --spec-type none (nextn_predict_layers=1 exists in GGUF but
#     MTP/speculative decoding is a net loss on this hardware; user requirement)
#   * KV cache q8_0 (-ctk/-ctv q8_0): near-lossless; tiny KV on hybrid anyway
#   * -fa on, -np 1, hybrid SSM: NO --cache-reuse, NO context shift
#       (--no-context-shift); hybrid recurrent state can't reuse prefixes
#   * -fit on (auto GPU/CPU split to fit 12GB VRAM); NOT combined with -ngl;
#     -lm mmap; CPU-MoE auto (MoE experts stream from RAM; only 8+1 read/token)
#   * -t 8 -tb 16 (generation vs batch threads; 8c/16t Ryzen, SMT threads for pp)
#   * -b 1024 -ub 512
#   * stability (local Qwen3.5/3.6-hybrid + Qwen4 findings; measured on Qwen4):
#       min_p 0.05, presence_penalty 1.0, repeat_penalty 1.0 (last_n 64),
#       freq 0, no fixed seed, reasoning OFF (measured better factuality +
#       no think-block repetition + faster), non-context-shift
#   * sampling: top_k 20 + top_p 0.95 (card); temp 0.6 chosen for factuality +
#       anti-loop on hybrid (card temp=1.0 ALSO measured 24/24 + no loops;
#       set TEMP=1.0 to match the model card exactly)
#   * timeout 1800; n_predict MAX_TOKENS; OpenAI-compatible port
#
# Verified numbers (this hardware): see header + docs. Vision verified with a
# live image test. Run scripts/benchmark_qwen4_context.sh to re-sweep 64K-256K.
# =============================================================================

BASE_DIR="${BASE_DIR:-${HOME}/AI}"
MODEL_DIR="${MODEL_DIR:-$BASE_DIR/models/Qwen4-35B-A3B-OpenUncensored}"
MODEL_PATH="${MODEL_PATH:-$MODEL_DIR/OpenUncensored_Qwen4-35B-A3B-Uncensored-Q4_K_L.gguf}"
MMPROJ_PATH="${MMPROJ_PATH:-$MODEL_DIR/mmproj-OpenUncensored_Qwen4-35B-A3B-Uncensored-bf16.gguf}"
MODEL_NAME="${MODEL_NAME:-Qwen4-35B-A3B-Uncensored}"
PORT="${PORT:-8080}"

# --- context ---------------------------------------------------------------
CTX_SIZE="${CTX_SIZE:-262144}"          # 256K; native max 1048576; sweep-tested 64K-256K

# --- engine ----------------------------------------------------------------
ENGINE_DIR="${ENGINE_DIR:-$BASE_DIR/engines/llama.cpp-qwen4/build/bin}"
LLAMA_BIN="${LLAMA_BIN:-$ENGINE_DIR/llama-server}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.1}"
export LD_LIBRARY_PATH="$ENGINE_DIR:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export CUDA_HOME

# --- hardware / memory -----------------------------------------------------
THREADS="${THREADS:-8}"
TB_THREADS="${TB_THREADS:-16}"
BATCH_SIZE="${BATCH_SIZE:-1024}"
UBATCH_SIZE="${UBATCH_SIZE:-512}"
KV_CACHE_TYPE="${KV_CACHE_TYPE:-q8_0}"
FIT_TARGET="${FIT_TARGET:-1024}"
LOAD_MODE="${LOAD_MODE:-mmap}"
CACHE_RAM="${CACHE_RAM:-2048}"
MAX_TOKENS="${MAX_TOKENS:-16384}"

# --- chat template ---------------------------------------------------------
# Embedded Qwen4 template is used by default; mirror at
# docs/models/Qwen4-35B-A3B-Uncensored/chat_template.jinja / models/chat_template_qwen4.jinja
CHAT_TEMPLATE="${CHAT_TEMPLATE:-$BASE_DIR/models/chat_template_qwen4.jinja}"

# --- MTP / speculative decoding: OFF ---------------------------------------
# model has qwen4exp.nextn_predict_layers=1; NOT enabled. Hard requirement.
SPEC_TYPE="${SPEC_TYPE:-none}"

# --- vision ----------------------------------------------------------------
MMPROJ_ENABLED="${MMPROJ_ENABLED:-1}"   # 1 = vision on (mmproj + offload); 0 = text-only
MMPROJ_OFFLOAD="${MMPROJ_OFFLOAD:-1}"

# --- reasoning -------------------------------------------------------------
REASONING="${REASONING:-off}"           # off measured better; on + budget 4096 available
REASONING_BUDGET="${REASONING_BUDGET:-4096}"
REASONING_FORMAT="${REASONING_FORMAT:-auto}"

# --- sampling (factuality > stability > speed; no fixed seed) --------------
TEMP="${TEMP:-0.6}"
TOP_P="${TOP_P:-0.95}"
TOP_K="${TOP_K:-20}"
MIN_P="${MIN_P:-0.05}"
PRESENCE_PENALTY="${PRESENCE_PENALTY:-1.0}"
REPEAT_PENALTY="${REPEAT_PENALTY:-1.0}"
REPEAT_LAST_N="${REPEAT_LAST_N:-64}"
FREQUENCY_PENALTY="${FREQUENCY_PENALTY:-0.0}"
SEED="${SEED:-}"                        # empty = random; set for reproducibility only

# --- stability -------------------------------------------------------------
TIMEOUT="${TIMEOUT:-1800}"

# ---------------------------------------------------------------------------
for f in "$MODEL_PATH" "$LLAMA_BIN"; do
    [[ -e "$f" ]] || { echo "Missing: $f" >&2; exit 1; }
done

# verify llama.cpp can load this architecture (pre-tokenizer `qwen4`, qwen4exp)
if ! "$LLAMA_BIN" --version 2>&1 | head -1 | grep -qE '1\.[0-9]|b129[6-9][0-9]|b1[3-9][0-9]{3}'; then
    echo "WARNING: engine version not verified >= b12969; qwen4exp needs llama.cpp b12969+." >&2
fi

MMPROJ_ARGS=()
if [[ "$MMPROJ_ENABLED" == "1" ]]; then
    [[ -f "$MMPROJ_PATH" ]] || { echo "Missing mmproj: $MMPROJ_PATH" >&2; exit 1; }
    MMPROJ_ARGS+=(--mmproj "$MMPROJ_PATH")
    if [[ "$MMPROJ_OFFLOAD" == "1" ]]; then MMPROJ_ARGS+=(--mmproj-offload); else MMPROJ_ARGS+=(--no-mmproj-offload); fi
fi

TEMPLATE_ARGS=(--jinja)
if [[ -n "$CHAT_TEMPLATE" ]]; then
    [[ -f "$CHAT_TEMPLATE" ]] || { echo "Missing chat template: $CHAT_TEMPLATE" >&2; exit 1; }
    TEMPLATE_ARGS+=(--chat-template-file "$CHAT_TEMPLATE")
fi

SEED_ARGS=(); [[ -n "$SEED" ]] && SEED_ARGS+=(--seed "$SEED")
REASON_ARGS=(--reasoning "$REASONING" --reasoning-format "$REASONING_FORMAT" --reasoning-budget "$REASONING_BUDGET")

echo "=============================================================="
echo "Qwen4-35B-A3B-Uncensored (OpenUncensored Q4_K_L) + VISION"
echo "  engine : $("$LLAMA_BIN" --version 2>&1 | head -1)"
echo "  model  : $MODEL_PATH"
echo "  mmproj : ${MMPROJ_ARGS[*]:-<none>}   (vision: $([ "$MMPROJ_ENABLED" = 1 ] && echo ON || echo OFF))"
echo "  ctx=$CTX_SIZE kv=$KV_CACHE_TYPE t=$THREADS tb=$TB_THREADS b=$BATCH_SIZE ub=$UBATCH_SIZE"
echo "  fit=on fitt=$FIT_TARGET lm=$LOAD_MODE cache-ram=$CACHE_RAM np=1 fa=on"
echo "  MTP/speculative: OFF (--spec-type $SPEC_TYPE)"
echo "  reasoning=$REASONING budget=$REASONING_BUDGET format=$REASONING_FORMAT"
echo "  sampling temp=$TEMP top_p=$TOP_P top_k=$TOP_K min_p=$MIN_P presence=$PRESENCE_PENALTY repeat=$REPEAT_PENALTY last_n=$REPEAT_LAST_N freq=$FREQUENCY_PENALTY seed=${SEED:-<random>}"
echo "  port=$PORT  max_tokens=$MAX_TOKENS  timeout=$TIMEOUT"
echo "=============================================================="

exec "$LLAMA_BIN" \
    -m "$MODEL_PATH" \
    --alias "$MODEL_NAME" \
    -c "$CTX_SIZE" \
    -t "$THREADS" -tb "$TB_THREADS" \
    -b "$BATCH_SIZE" -ub "$UBATCH_SIZE" \
    -ctk "$KV_CACHE_TYPE" -ctv "$KV_CACHE_TYPE" \
    -fa on -np 1 \
    -fit on -fitt "$FIT_TARGET" \
    -lm "$LOAD_MODE" \
    --cache-ram "$CACHE_RAM" \
    --no-context-shift \
    --spec-type "$SPEC_TYPE" \
    "${MMPROJ_ARGS[@]}" \
    "${TEMPLATE_ARGS[@]}" \
    "${REASON_ARGS[@]}" \
    --n-predict "$MAX_TOKENS" \
    --temp "$TEMP" --top-p "$TOP_P" --top-k "$TOP_K" --min-p "$MIN_P" \
    --presence-penalty "$PRESENCE_PENALTY" --repeat-penalty "$REPEAT_PENALTY" \
    --repeat-last-n "$REPEAT_LAST_N" --frequency-penalty "$FREQUENCY_PENALTY" \
    "${SEED_ARGS[@]}" \
    --timeout "$TIMEOUT" \
    --host "${HOST:-127.0.0.1}" --port "$PORT"
