#!/bin/bash
set -euo pipefail

# =============================================================================
# Qwopus3.6-35B-A3B Uncensored-Genesis (APEX Maxi) - 128K CREATIVE PROFILE
# =============================================================================
#
# WHAT THIS IS NOW
#   A thin profile on top of the generalist engine. It used to be an
#   independent copy of the launch line carrying the card's
#   "General Creative" preset:
#     temp 0.6 / top_p 0.95 / top_k 20 / min_p 0.0 / seed 42
#     presence_penalty 0.0 / repetition_penalty 1.0
#   That is the combination that produced the repetition complaints:
#   min_p disabled, presence penalty off, a fixed seed, and a flat
#   temperature with a wide nucleus.
#
#   What is kept from the old profile: the injected creative persona
#   (System_Prompt_Creative.txt, via the patched template) and thinking OFF.
#   What changed: the sampling is now the generalist's proven one.
#     temp 0.7 / top_p 0.80 / top_k 20 / min_p 0.05
#     presence_penalty 1.0 / repetition_penalty 1.0 / no fixed seed
#   Measured: 11010 MiB VRAM, 10-50 tok/s, no repetition in the test suite.
#
# WHEN THE PERSONA ACTUALLY APPLIES
#   The template injects the persona ONLY when the client sends no
#   system/developer message. Hermes agent and OpenCode both send their own
#   system prompt, so for them this entry behaves like the generalist.
#   Use it from Open WebUI / a plain chat client, where no system message
#   is sent and the persona is what you get.
#
# Full derivation and test evidence:
#   docs/QWOPUS36_GENERALIST_PROFILE.md
# =============================================================================

export CTX_SIZE="${CTX_SIZE:-131072}"
export MODEL_PATH="${MODEL_PATH:-${HOME}/AI/models/Qwopus3.6-35B-A3B-Uncensored-Genesis-Hermes-APEX-Maxi.gguf}"
export MODEL_NAME="${MODEL_NAME:-Qwopus3.6-35B-A3B-Uncensored-Genesis-Hermes-APEX-Maxi-Creative}"
export CHAT_TEMPLATE="${CHAT_TEMPLATE:-${HOME}/AI/models/chat_template_qwen36_v21.4_creative.jinja}"
export THINKING="${THINKING:-0}"

exec ${HOME}/AI/scripts/run_qwopus3.6-35b_a3b_maxi_128k_generalist.sh "$@"
