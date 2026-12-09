#!/bin/bash
set -euo pipefail

# =============================================================================
# Spark-X2.6-4B-uncensored (Q4_K_M, mradermacher GGUF) - 256K CONTEXT
# =============================================================================
#
# Accuracy-first / fastest-accurate profile for the Q4_K_M quant at 256K.
# Same model as the Q8_0 entry, smaller weights -> more VRAM headroom. Every
# choice below is derived from the GGUF metadata of
#   ${HOME}/AI/models/Spark-X2.6-4B-uncensored.Q4_K_M.gguf
# (arch "spark2_5", XHToken Spark-X2.6-4B, apache-2.0, heretic/abliterated)
# plus llama.cpp defaults and the conventions already used in this repo.
#
# ARCHITECTURE (from GGUF, verified with llama-gguf):
#   36 blocks, n_embd 2560, ffn 10240, 16 Q heads / 4 KV heads,
#   key_length = value_length = 256, RMS eps 1e-6
#   Native context: spark2_5.context_length = 1,048,576 (1M)
#     -> 256K requested here needs NO YaRN / rope scaling (native >= 262144).
#   Hybrid sliding-window attention, LLAMA_SWA_TYPE_STANDARD:
#     sliding_window = 512, pattern [T,T,T,F] repeated
#     -> 27 SWA layers (cap at 512 tokens each) + 9 full-attention layers
#   RoPE freq_base 5,000,000 (full-attn, n_rot=64);
#   RoPE freq_base_swa 10,000 (SWA, n_rot=256). Handled automatically.
#   Gated attention (attn_gate sigmoid), GELU-parallel FFN. Fused attn_qkv.
#   vocab 131072 (gpt2-style tokenizer, pre "spark2_5"), output NOT tied.
#   Embedded chat template: enable_thinking default TRUE, thinking channel,
#     reasoning_effort 'high' (default) or 'low' only. add_bos/eos = false.
#
# Q4_K_M WEIGHTS:
#   4B params at Q4_K_M ~= 2.42 GiB in VRAM (file = 2,600,226,592 B).
#
# KV CACHE AT 256K (n_ctx 262144, n_seq_max 1, interleaved-SWA cache):
#   per token/layer = 4 KV heads x (256 K + 256 V) = 512 elems
#   f16 : 4096 B   q8_0: 2176 B   q4_0: 1152 B   (x1.0625 / x0.5625 quant)
#   9 full-attn layers scale with full context; 27 SWA layers cap at 512.
#   f16  KV @256K ~= 9.00 GiB   -> ~11.4 GiB w/ weights: DOES NOT fit 12 GiB
#   q8_0 KV @256K ~= 4.76 GiB   -> total ~7.2 GiB w/ weights + buffers: FITS
#   q4_0 KV @256K ~= 2.53 GiB   -> fits easily but measurably hurts accuracy
# Chosen: q8_0 K + q8_0 V + flash-attention ON. On this card f16 KV is actually
# slightly FASTER than q8_0 (no dequant; llama-bench tg 91.3 vs 87.2 t/s), but
# f16 @256K (~9.0 GiB) does NOT fit beside the weights on a 12 GiB card, so
# q8_0 is the only near-lossless option that fits at 256K. Do NOT add --swa-full
# (would make SWA layers hold full ctx, ~20 GiB KV). NOT hybrid-SSM, so
# --cache-reuse is left at safe defaults; no draft model here.
#
# PERFORMANCE KNOBS (12 GiB RTX 3060-class card, full GPU offload):
#   -ngl all            every layer + output projection in VRAM
#   -fa on              flash attention
#   -ctk q8_0 -ctv q8_0 quantized KV (near-lossless, less bandwidth)
#   -b 4096 -ub 2048    large batch / micro-batch for fast prompt processing
#   -c 262144           256K context
#   -np 1               single slot = full per-user throughput + no ctx sharing
#   -t 8  -tb 16        CPU threads (Ryzen 7 5700X 8C/16T); GPU-bound anyway
#   -lm mmap            mmap weights (low load RAM; 62 GB system RAM)
#   --cache-ram 2048    2 GiB RAM prompt cache
#   --no-context-shift  never silently drop tokens -> accuracy at full 256K
#   --jinja             use embedded Spark2.5 chat template
#
# NOTE FIT/VRAM: with nothing else on the GPU, ~7.2 GiB is needed (vs ~9.6 GiB
# for the Q8_0 256K profile). The orchestrator frees conflicting processes
# before launching (kill_conflicting_processes); do not run this beside another
# loaded model on a 12 GiB card.
#
# SAMPLING (model-author defaults embedded in GGUF; accuracy-first):
#   temp 1.0 / top_p 0.95 / top_k disabled / no repeat/presence/frequency
#   penalty / no fixed seed. NOTE: llama.cpp picks up general.sampling.* from
#   the GGUF; explicit flags below pin the same values. If agentic non-
#   repetition matters, this repo's house anti-loop variant is:
#     TOP_K=20 MIN_P=0.05 PRESENCE_PENALTY=1.0 REPEAT_PENALTY=1.0
#   (all env-overridable below). Q4_K_M weights are slightly lossier than Q8_0
#   but within noise for normal prompts; q8_0 KV keeps the cache near-lossless.
#
# THINKING:
#   Embedded template defaults enable_thinking=true; --reasoning on (default
#   here) + --reasoning-format auto extracts the thinking channel into
#   `reasoning_content`. reasoning_effort is left at template default 'high'
#   (this template accepts ONLY high/low; do NOT pass 'medium'). Set
#   REASONING=off for fastest (non-thinking) generation; accuracy drops on
#   hard prompts. REASONING_BUDGET (4096 default here) caps thinking so it
#   cannot eat the whole output budget and truncate the reason.
# =============================================================================

MODEL_PATH="${MODEL_PATH:-${HOME}/AI/models/Spark-X2.6-4B-uncensored.Q4_K_M.gguf}"
MODEL_NAME="${MODEL_NAME:-Spark-X2.6-4B-uncensored.Q4_K_M}"
PORT="${PORT:-8080}"
CTX_SIZE="${CTX_SIZE:-262144}"          # 256K; native max is 1,048,576
THREADS="${THREADS:-8}"
TB_THREADS="${TB_THREADS:-16}"
BATCH_SIZE="${BATCH_SIZE:-4096}"
UBATCH_SIZE="${UBATCH_SIZE:-2048}"
KV_CACHE_TYPE="${KV_CACHE_TYPE:-q8_0}"
GPU_LAYERS="${GPU_LAYERS:-all}"
LOAD_MODE="${LOAD_MODE:-mmap}"
CACHE_RAM="${CACHE_RAM:-2048}"
MAX_TOKENS="${MAX_TOKENS:-16384}"

# Patched Spark2.5 template (accepts high/low and maps any other effort, e.g.
# client-sent 'xhigh', to 'high' instead of raising a Jinja 400). Override with
# your own .jinja file if needed.
CHAT_TEMPLATE="${CHAT_TEMPLATE:-${HOME}/AI/models/chat_template_spark2_5.jinja}"

# Thinking (model default ON). REASONING=off disables; effort stays template
# default ('high'); this template only accepts 'high' or 'low'.
REASONING="${REASONING:-on}"
REASONING_FORMAT="${REASONING_FORMAT:-auto}"
# Bounded reasoning: cap thinking tokens so a runaway trace cannot consume the
# whole --n-predict budget and get cut off mid-thought (the "truncated reason"
# symptom). -1 = unrestricted, 0 = no thinking, N>0 = thinking token budget.
REASONING_BUDGET="${REASONING_BUDGET:-4096}"
REASONING_BUDGET_MESSAGE="${REASONING_BUDGET_MESSAGE:-OK, I've thought long enough. Let's answer.}"
# Template default effort; only 'high'/'low' are valid. The patched template
# maps anything else a client sends (e.g. 'xhigh') to this value.
REASONING_EFFORT="${REASONING_EFFORT:-high}"
if [[ "$REASONING" == "on" ]]; then
  REASONING_ARGS=(--reasoning on)
  MODE_LABEL="THINKING"
else
  REASONING_ARGS=(--reasoning off)
  MODE_LABEL="NON-THINKING"
fi

# Model-author sampling (see header). House anti-loop overrides documented.
TEMP="${TEMP:-1.0}"
TOP_P="${TOP_P:-0.95}"
TOP_K="${TOP_K:-0}"                     # 0 disables top-k (author: no top-k)
MIN_P="${MIN_P:-0.0}"
PRESENCE_PENALTY="${PRESENCE_PENALTY:-0.0}"
REPEAT_PENALTY="${REPEAT_PENALTY:-1.0}"
REPEAT_LAST_N="${REPEAT_LAST_N:-64}"
FREQUENCY_PENALTY="${FREQUENCY_PENALTY:-0.0}"
SEED="${SEED:-}"

LLAMA_BIN="${LLAMA_BIN:-${HOME}/AI/engines/llama.cpp/build/bin/llama-server}"

export LD_LIBRARY_PATH="${HOME}/AI/engines/llama.cpp/build/bin:/usr/local/cuda-13.1/lib64:${LD_LIBRARY_PATH:-}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.1}"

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

echo "Starting Spark-X2.6-4B-uncensored Q4_K_M - $((CTX_SIZE / 1024))K - ${MODE_LABEL}"
echo "Context: ${CTX_SIZE} | KV:${KV_CACHE_TYPE} | GPU layers:${GPU_LAYERS} | Threads: ${THREADS}/${TB_THREADS} | Batch:${BATCH_SIZE}/${UBATCH_SIZE} | Output cap:${MAX_TOKENS} | Load:${LOAD_MODE}"
echo "Sampling: temp=${TEMP} top_p=${TOP_P} top_k=${TOP_K} min_p=${MIN_P} presence=${PRESENCE_PENALTY} repeat=${REPEAT_PENALTY} (last_n=${REPEAT_LAST_N}) freq=${FREQUENCY_PENALTY}"
echo "Reasoning: ${REASONING} format=${REASONING_FORMAT} budget=${REASONING_BUDGET} effort=${REASONING_EFFORT}"
echo "Template: ${CHAT_TEMPLATE:-<embedded in GGUF>}"

"$LLAMA_BIN" \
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
  -fa on \
  -np 1 \
  --cache-ram "$CACHE_RAM" \
  --no-context-shift \
  -lm "$LOAD_MODE" \
  "${TEMPLATE_ARGS[@]}" \
  "${REASONING_ARGS[@]}" \
  --reasoning-format "$REASONING_FORMAT" \
  --reasoning-effort "$REASONING_EFFORT" \
  --reasoning-budget "$REASONING_BUDGET" \
  --reasoning-budget-message "$REASONING_BUDGET_MESSAGE" \
  --n-predict "$MAX_TOKENS" \
  --temp "$TEMP" \
  --top-p "$TOP_P" \
  --top-k "$TOP_K" \
  --min-p "$MIN_P" \
  --repeat-penalty "$REPEAT_PENALTY" \
  --repeat-last-n "$REPEAT_LAST_N" \
  --presence-penalty "$PRESENCE_PENALTY" \
  --frequency-penalty "$FREQUENCY_PENALTY" \
  "${SEED_ARGS[@]}" \
  --timeout 1800 \
  --host "${HOST:-127.0.0.1}" \
  --port "$PORT"