#!/bin/bash
set -euo pipefail

# =============================================================================
# Qwopus3.6-35B-A3B Uncensored-Genesis (APEX Maxi) - 256K CREATIVE PROFILE
# =============================================================================
#
# Same persona and sampling as run_qwopus3.6-35b_a3b_maxi_128k_creative.sh:
#   temp 0.7 / top_p 0.80 / top_k 20 / min_p 0.05
#   presence 1.0 / repeat 1.0 / no fixed seed, thinking OFF.
#
# The 256K memory recipe is the one measured in
# run_qwopus3.6-35b_a3b_maxi_256k.sh (2026-11-11, same Maxi GGUF):
#   - --n-cpu-moe 33 : 7 of 40 MoE layers keep experts on the GPU.
#                      --n-cpu-moe 32 measured 11918 MiB and died with a
#                      CUDA OOM during warmup, so 33 is the fastest safe value.
#   - no MoE cache   : f16 KV alone is 5120 MiB at 256K. There is no room for
#                      a useful hot-expert cache at this context.
#   - -b 1024 -ub 512: -ub 1024 OOMs at 256K; -ub 512 keeps the compute
#                      buffer at ~560 MiB.
#   - -lm mmap       : no 23.5 GiB pinned allocation. The GGUF stays in the
#                      page cache and can be reclaimed under memory pressure.
#   Measured: 11390 MiB VRAM of 12288 MiB (~7% headroom), ~28 tok/s at ~154K.
#
# Why not keep the 128K cached profile and just raise -c?
#   The 128K profile is already ~11.0 GiB with a 5632 MiB expert cache.
#   256K adds 2560 MiB of f16 KV, which would exceed 12 GiB. The only ways to
#   fit are (a) this script: f16 KV + no cache, or (b) quantise KV (q8_0 or
#   q4_0) so the cache can stay. (a) preserves KV accuracy and avoids a
#   23.5 GiB pinned allocation; it is the conservative choice.
#
# If 256K feels too slow, the cheaper middle ground is a 192K context
# (196608 tokens) with MOE_CACHE_MIB=4608: that keeps f16 KV and restores
# most of the hot-expert cache.
# =============================================================================

export CTX_SIZE="${CTX_SIZE:-262144}"
export MODEL_PATH="${MODEL_PATH:-${HOME}/AI/models/Qwopus3.6-35B-A3B-Uncensored-Genesis-Hermes-APEX-Maxi.gguf}"
export MODEL_NAME="${MODEL_NAME:-Qwopus3.6-35B-A3B-Uncensored-Genesis-Hermes-APEX-Maxi-Creative-256K}"
export CHAT_TEMPLATE="${CHAT_TEMPLATE:-${HOME}/AI/models/chat_template_qwen36_v21.4_creative.jinja}"

# Ignore THINKING=1 leaked by the orchestrator after selecting entry 20/21.
# Opt in explicitly with CREATIVE_THINKING=1 when launching this script.
export THINKING="${CREATIVE_THINKING:-0}"

# Proven 256K memory recipe.
export N_CPU_MOE="${N_CPU_MOE:-33}"
export MOE_CACHE_MIB="${MOE_CACHE_MIB:-0}"
export BATCH_SIZE="${BATCH_SIZE:-1024}"
export UBATCH_SIZE="${UBATCH_SIZE:-512}"
export KV_CACHE_TYPE="${KV_CACHE_TYPE:-f16}"
export LOAD_MODE="${LOAD_MODE:-mmap}"
export MAX_TOKENS="${MAX_TOKENS:-16384}"

exec ${HOME}/AI/scripts/run_qwopus3.6-35b_a3b_maxi_128k_generalist.sh "$@"
