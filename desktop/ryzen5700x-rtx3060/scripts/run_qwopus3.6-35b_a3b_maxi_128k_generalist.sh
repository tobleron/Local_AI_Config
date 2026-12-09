#!/bin/bash
set -euo pipefail

# =============================================================================
# Qwopus3.6-35B-A3B Uncensored-Genesis (APEX Maxi) - 128K GENERALIST
# =============================================================================
#
# Stable, balanced general-purpose profile for agentic use (Hermes agent).
# The APEX Maxi sibling of the Mini generalist script; the only differences
# are the GGUF and the MoE cache size (Mini is 4.16 GiB smaller on disk, so
# the hot-expert cache can be 512 MiB larger).
#
# Architecture (identical to the Maxi, verified in the GGUF):
#   qwen35moe, 40 blocks (41 with MTP), 256 experts / 8 used,
#   hybrid SSM (Gated DeltaNet) + full attention 3:1
#   (only 10 of 40 layers hold KV), 2 KV heads, 256-wide K/V,
#   n_ctx_train = 262144.
#
# -----------------------------------------------------------------------------
# WHY THESE SAMPLING VALUES  (researched 2026-11-13)
# -----------------------------------------------------------------------------
# Sources:
#   - Qwen/Qwen3.6-35B-A3B model card "Best Practices -> Sampling Parameters"
#   - qwen.readthedocs.io llama.cpp guide
#   - QwenLM/Qwen3.8 issue #88 (official Qwen3.5-35B-A3B, repetition loops)
#   - HF Qwen/Qwen3.6-35B-A3B discussions #20 and #51
#   - LuffyTheFox/Qwopus3.6-...-MTP-GGUF model card + pinned discussion #3
#
#   THINKING=0 (default, what Hermes agent should use):
#     temp 0.7 / top_p 0.80 / top_k 20 / min_p 0.05
#     presence_penalty 1.0 / repetition_penalty 1.0
#     -> temp/top_p/top_k are the upstream "Instruct (non-thinking) mode"
#        values and also the Qwopus card's non-thinking general profile.
#     -> min_p 0.05 is llama.cpp's own default. The upstream card says 0.0,
#        but 0.0 *disables* the filter; 0.05 trims the low-information tail
#        that drives "safe repetition" loops without touching quality.
#     -> presence_penalty 1.0 instead of upstream 1.5: llama.cpp subtracts
#        the penalty from the logit of every already-generated token
#        (src/llama-sampler.cpp:2983), so 1.5 starts eating legitimate
#        repeats in tool-call JSON / paths. 1.0 still breaks loops.
#     -> repetition_penalty stays 1.0 (upstream and the model card both say
#        "disabled"). The old 1.05 from the Hermes script was never in any
#        official source and it divides logits of the last 64 generated
#        tokens - exactly where code identifiers and JSON keys live.
#     -> penalties only ever see tokens generated during THIS response
#        (llama_sampler_penalties_accept), so a 128K prompt is never
#        penalised and instruction following is unaffected.
#
#   THINKING=1 (opt-in, for reasoning-heavy work):
#     temp 0.95 / top_p 0.95 / top_k 20 / min_p 0.05
#     presence_penalty 1.25 / repetition_penalty 1.0
#     + --reasoning-budget 4096 and a graceful closing message, because the
#       documented loop of this model family lives INSIDE the think block
#       (17.4% of official Qwen3.5-35B-A3B LiveCodeBench samples never
#       emitted </think>; 84% of those were repetition loops).
#     temp 0.95 matches the Qwopus card's thinking-general profile;
#     upstream's own answer to the looping issue was temp 1.0 + presence 1.5,
#     so this is the conservative midpoint.
#
# -----------------------------------------------------------------------------
# WHY THE PERFORMANCE VALUES ARE WHAT THEY ARE
# -----------------------------------------------------------------------------
# Measured on RTX 3060 12GB + Ryzen 7 5700X (16 threads), 2026-11-11:
#   --n-cpu-moe 40 + --moe-cache-mib : the card's "force MoE weights onto
#       CPU for 40 layers" plus llama.cpp's SLRU hot-expert cache. Turns the
#       card's 42.72 tok/s into 60.35 tok/s at the same VRAM. Requires ALL
#       experts of a layer to be host-resident, hence n-cpu-moe 40.
#   -lm none : with CPU tensor overrides llama.cpp warns that mmap reads
#       page-faulted file pages; -lm none measured +5.6% tok/s
#       (57.15 -> 60.35). Cost: the GGUF is resident in RAM
#       (Maxi 23.47 GiB, Mini 19.31 GiB) instead of page-cached.
#   -ctk/-ctv f16 : KV is never quantised (no accuracy compromise). f16 is
#       also FASTER than q8_0 at long context (28.3 vs 21.3 tok/s).
#   -ub 2048 : the CPU MoE GEMMs dominate; sweep at 64K gave
#       ub 256 -> 345, 512 -> 561, 1024 -> 887, 2048 -> 1295 tok/s.
#       ub 4096 needs a 2116 MiB compute buffer at 128K and CRASHED the
#       server with a CUDA OOM during warmup - do not raise it.
#   -t 8 / -tb 16 : -t 16 (SMT) measured 25.1 vs 41.0 tok/s = 39% LOSS.
#   --cache-reuse : a no-op for this model (hybrid SSM context cannot
#       shift); the server disables it anyway.
#   MTP speculation : measured SLOWER (47.36 vs 60.35 tok/s) and needs its
#       own KV cache, which does not fit at 128K f16. Deliberately absent.
#
# -----------------------------------------------------------------------------
# VRAM BUDGET (measured, Maxi)
# -----------------------------------------------------------------------------
#   weights on GPU ...... ~606 MiB   (attention/shared/SSM/embeds only)
#   MoE cache .......... 6144 MiB    (hot experts, device memory)
#   KV cache f16 ...... 2560 MiB    (131072 tok x 20 KiB/tok)
#   compute buffer ..... ~1028 MiB   (ub 2048)
#   CUDA context ....... ~135 MiB
#   => ~11024 MiB of 12288 MiB, ~10.3% headroom.
#   If the MoE cache does not fit, drop MOE_CACHE_MIB to 5120 or 4608.
#   Going below ~4000 MiB loses the win (falls back to card speed).
# =============================================================================

# -----------------------------------------------------------------------------
# THIS SCRIPT IS THE ENGINE OF THE WHOLE PROFILE FAMILY
# -----------------------------------------------------------------------------
# The other Qwopus profiles are thin wrappers around this file; they only set
# MODEL_NAME / CHAT_TEMPLATE / THINKING and whatever sampling overrides they
# need, then exec this script. One place to tune, no drift between profiles.
#
#   run_qwopus3.6-35b_a3b_{mini,maxi}_128k.sh            -> legacy alias
#   run_qwopus3.6-35b_a3b_{mini,maxi}_128k_creative.sh   -> + creative persona
#   run_qwopus3.6-35b_a3b_{mini,maxi}_128k_coder.sh      -> + coder persona, thinking
#
# Every knob below is overridable from the environment, which is how the
# wrappers configure themselves:
#   MODEL_PATH MODEL_NAME PORT CTX_SIZE THREADS TB_THREADS BATCH_SIZE
#   UBATCH_SIZE KV_CACHE_TYPE GPU_LAYERS N_CPU_MOE MOE_CACHE_MIB LOAD_MODE
#   CACHE_RAM MAX_TOKENS CHAT_TEMPLATE THINKING REASONING_BUDGET
#   TEMP TOP_P TOP_K MIN_P REPEAT_PENALTY REPEAT_LAST_N PRESENCE_PENALTY
#   FREQUENCY_PENALTY SEED
#
# -----------------------------------------------------------------------------
# TESTED 2026-11-13 on RTX 3060 12GB + Ryzen 7 5700X (16 threads)
# -----------------------------------------------------------------------------
#   server start   : OK, VRAM 11010 MiB of 12288 MiB
#   core suite     : 7/7 clean (explain / code / long-form / tool call /
#                    3-turn memory / follow-up). 0 repetition hits.
#   tool calling   : get_weather({"city":"Athens","unit":"celsius"}) emitted
#                    with finish_reason=tool_calls, args valid JSON.
#   agentic loop   : 4 parallel tool calls in 1 round, then a correct summary
#                    of the tool results. No repeated identical tool call.
#   long context   : 121,909-token prompt answered correctly (the needle
#                    "ZEPHYR-4417-ALPHA" was recovered verbatim).
#   thinking mode  : OK, reasoning_content returned; --reasoning-budget was
#                    verified to cut reasoning and inject the closing message
#                    (tested with a 256-token budget).
#   speed          : 10-50 tok/s generation, ~500-870 tok/s prompt
#                    processing at long context.
#
#   NOT reproduced: a hard repetition loop, in either thinking or non-thinking
#   mode, with 8 loop-prone prompts x 4 sampling profiles. The upstream
#   failure mode of this model family (a loop inside the think block) is
#   therefore guarded here by (a) non-thinking by default, (b) min_p 0.05,
#   (c) presence_penalty 1.0, (d) --reasoning-budget on the thinking profile.
#
# HERMES AGENT NOTES
#   - Set the client-side max_tokens to >= 8192. With thinking enabled the
#     model spends 300-4000 tokens on reasoning before the answer, so a tight
#     cap truncates the reply (or a tool call) mid-stream.
#   - A client may switch thinking per request with
#     "chat_template_kwargs": {"enable_thinking": true} or
#     "reasoning_effort": "none", regardless of the server default.
#   - Tool results must be real payloads. With stub results ({"result":"ok"})
#     the model re-issued the identical tool calls for 3 rounds.
#   - -np 1 = one 128K slot. For parallel Hermes subagents use -np 2, which
#     halves the per-slot context to 64K.
# =============================================================================

MODEL_PATH="${MODEL_PATH:-${HOME}/AI/models/Qwopus3.6-35B-A3B-Uncensored-Genesis-Hermes-APEX-Maxi.gguf}"
MODEL_NAME="${MODEL_NAME:-Qwopus3.6-35B-A3B-Uncensored-Genesis-Hermes-APEX-Maxi-Generalist}"
PORT="${PORT:-8080}"
CTX_SIZE="${CTX_SIZE:-131072}"
THREADS="${THREADS:-8}"
TB_THREADS="${TB_THREADS:-16}"
BATCH_SIZE="${BATCH_SIZE:-4096}"
UBATCH_SIZE="${UBATCH_SIZE:-2048}"
KV_CACHE_TYPE="${KV_CACHE_TYPE:-f16}"
GPU_LAYERS="${GPU_LAYERS:-all}"
N_CPU_MOE="${N_CPU_MOE:-40}"
MOE_CACHE_MIB="${MOE_CACHE_MIB:-5632}"
LOAD_MODE="${LOAD_MODE:-none}"
CACHE_RAM="${CACHE_RAM:-2048}"
MAX_TOKENS="${MAX_TOKENS:-16384}"

# Chat template: the CLEAN v21.4 template (no personality injection).
# Hermes agent sends its own system prompt, so an injected personality
# would be dead weight. Set CHAT_TEMPLATE="" to fall back to the template
# embedded in the GGUF.
CHAT_TEMPLATE="${CHAT_TEMPLATE-${HOME}/AI/models/chat_template_qwen36_v21.4.jinja}"

# 0 = non-thinking generalist (default, use this for Hermes agent)
# 1 = thinking profile with a hard reasoning budget
THINKING="${THINKING:-0}"
REASONING_BUDGET="${REASONING_BUDGET:-4096}"
REASONING_BUDGET_MESSAGE="${REASONING_BUDGET_MESSAGE:-OK, I've thought long enough. Let's answer.}"

# Shared sampling (both modes)
# Optimized for agentic tool-call use (hermes). See docs/QWOPUS36_GENERALIST_PROFILE.md.
TOP_K="${TOP_K:-20}"
MIN_P="${MIN_P:-0.05}"
REPEAT_PENALTY="${REPEAT_PENALTY:-1.0}"
REPEAT_LAST_N="${REPEAT_LAST_N:-64}"
FREQUENCY_PENALTY="${FREQUENCY_PENALTY:-0.0}"

# Optional fixed seed for reproducible A/B runs (unset = random)
SEED="${SEED:-}"

if [[ "$THINKING" == "1" ]]; then
    TEMP="${TEMP:-0.95}"
    TOP_P="${TOP_P:-0.95}"
    PRESENCE_PENALTY="${PRESENCE_PENALTY:-1.25}"
    REASONING_ARGS=(--reasoning on --reasoning-budget "$REASONING_BUDGET"
                    --reasoning-budget-message "$REASONING_BUDGET_MESSAGE")
    MODE_LABEL="THINKING (budget ${REASONING_BUDGET})"
else
    TEMP="${TEMP:-0.7}"
    TOP_P="${TOP_P:-0.80}"
    PRESENCE_PENALTY="${PRESENCE_PENALTY:-1.0}"
    REASONING_ARGS=(--reasoning off)
    MODE_LABEL="NON-THINKING"
fi

LLAMA_BIN="${LLAMA_BIN:-${HOME}/AI/engines/llama.cpp/build/bin/llama-server}"

export LD_LIBRARY_PATH="${HOME}/AI/engines/llama.cpp/build/bin:/usr/local/cuda-13.1/lib64:${LD_LIBRARY_PATH:-}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.1}"

if [[ ! -f "$MODEL_PATH" ]]; then
  echo "Missing model: $MODEL_PATH" >&2
  exit 1
fi

# MOE_CACHE_MIB=0 -> omit the flag entirely. That is the card-literal,
# low-VRAM operating point (measured 5050 MiB for the Mini with
# --n-cpu-moe 40 -lm mmap), useful on 8 GB cards or when a second model
# must share the GPU. It costs ~30% generation speed.
MOE_ARGS=(--n-cpu-moe "$N_CPU_MOE")
if [[ "$MOE_CACHE_MIB" != "0" ]]; then
  MOE_ARGS+=(--moe-cache-mib "$MOE_CACHE_MIB")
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

echo "Starting Qwopus3.6-35B-A3B Uncensored Genesis APEX Maxi - $((CTX_SIZE / 1024))K GENERALIST - ${MODE_LABEL}"
if [[ "$MOE_CACHE_MIB" == "0" ]]; then
  CACHE_DESC="CPU MoE:${N_CPU_MOE} (no expert cache)"
else
  CACHE_DESC="CPU MoE:${N_CPU_MOE} + ${MOE_CACHE_MIB}MiB cache"
fi
echo "Context: ${CTX_SIZE} | KV:${KV_CACHE_TYPE} | GPU layers:${GPU_LAYERS} | ${CACHE_DESC} | Threads: ${THREADS}/${TB_THREADS} | Batch:${BATCH_SIZE}/${UBATCH_SIZE} | Load:${LOAD_MODE}"
echo "Sampling: temp=${TEMP} top_p=${TOP_P} top_k=${TOP_K} min_p=${MIN_P} presence=${PRESENCE_PENALTY} repeat=${REPEAT_PENALTY} (last_n=${REPEAT_LAST_N}) freq=${FREQUENCY_PENALTY}"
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
  "${MOE_ARGS[@]}" \
  -fa on \
  -np 1 \
  --cache-ram "$CACHE_RAM" \
  --no-context-shift \
  -lm "$LOAD_MODE" \
  "${TEMPLATE_ARGS[@]}" \
  "${REASONING_ARGS[@]}" \
  --reasoning-format deepseek \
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
