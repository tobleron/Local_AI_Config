#!/bin/bash
set -euo pipefail

# =============================================================================
# Qwopus3.6-35B-A3B Uncensored-Genesis (APEX Mini) - 128K CODER PROFILE
#   (thinking ON)
# =============================================================================
#
# WHAT THIS IS NOW
#   A thin profile on top of the generalist engine. It used to be an
#   independent copy of the launch line carrying the card's
#   "Coding/precise tasks" preset:
#     temp 0.6 / top_p 0.95 / top_k 20 / min_p 0.0 / seed 42
#     presence_penalty 0.0 / repetition_penalty 1.0, thinking ON, no
#     reasoning budget
#   That is the combination that produced the repetition complaints, and the
#   missing --reasoning-budget is what let a runaway think block run to the
#   end of the token budget.
#
#   What is kept from the old profile: the injected coding persona
#   (System_Prompt_Coding.txt, via the patched template), thinking ON, and
#   the card's precise-coding temperature (0.6).
#   What changed: the anti-loop knobs and a hard reasoning budget.
#     temp 0.6 / top_p 0.95 / top_k 20 / min_p 0.05
#     presence_penalty 1.0 / repetition_penalty 1.0 / no fixed seed
#     --reasoning on --reasoning-budget 4096
#       + "OK, I've thought long enough. Let's answer."
#   Measured: 11216 MiB VRAM, 46-70 tok/s, no repetition in the test suite,
#   and the reasoning budget verified to cut a runaway think block.
#
# WHEN THE PERSONA ACTUALLY APPLIES
#   The template injects the persona ONLY when the client sends no
#   system/developer message. Hermes agent and OpenCode both send their own
#   system prompt, so for them this entry behaves like the generalist's
#   thinking profile.
#
# Full derivation and test evidence:
#   docs/QWOPUS36_GENERALIST_PROFILE.md
# =============================================================================

export CTX_SIZE="${CTX_SIZE:-131072}"
export MODEL_PATH="${MODEL_PATH:-${HOME}/AI/models/Qwopus3.6-35B-A3B-Uncensored-Genesis-Hermes-APEX-Mini.gguf}"
export MODEL_NAME="${MODEL_NAME:-Qwopus3.6-35B-A3B-Uncensored-Genesis-Hermes-APEX-Mini-Coder}"
export CHAT_TEMPLATE="${CHAT_TEMPLATE:-${HOME}/AI/models/chat_template_qwen36_v21.4_coder.jinja}"
export THINKING="${THINKING:-1}"
export TEMP="${TEMP:-0.6}"
export TOP_P="${TOP_P:-0.95}"
export PRESENCE_PENALTY="${PRESENCE_PENALTY:-1.0}"

exec ${HOME}/AI/scripts/run_qwopus3.6-35b_a3b_mini_128k_generalist.sh "$@"
