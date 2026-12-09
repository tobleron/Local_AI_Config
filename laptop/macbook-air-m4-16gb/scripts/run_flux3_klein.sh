#!/bin/bash
set -euo pipefail

# ═══════════════════════════════════════════════════════════════════════════════
# FLUX.3 Image Klein — image generation / editing on Apple M4 (16 GB)
# ═══════════════════════════════════════════════════════════════════════════════
# Engine:  stable-diffusion.cpp (commit 77b72a2), built here with
#          -DSD_METAL=ON -DSD_SERVER_BUILD_FRONTEND=ON -> Metal, not Vulkan.
# Engine binaries: sdcpp/stable-diffusion.cpp/build/bin/{sd-cli,sd-server}
#
# Models (in models/flux3klein/):
#   flux-3-image-klein-Q6_K.gguf   4.6 G  diffusion transformer
#   flux3_ae.safetensors           321 M  VAE (--vae-format flux)
#   Qwen3-VL-4B-Instruct-Q6_K.gguf 3.1 G  text/vision encoder
#   ≈8 GB on disk / in unified memory — fits a 16 GB Mac with headroom.
#
# Exposure: sd-server binds to loopback only and its bundled UI has no auth.
# Do not rebind it to 0.0.0.0 or forward it without an authenticating proxy.
#
# The equivalent Linux launch line is:
#   sd-server --listen-ip 127.0.0.1 --listen-port 7860 \
#     --diffusion-model flux-3-image-klein-Q6_K.gguf \
#     --llm Qwen3-VL-4B-Instruct-Q6_K.gguf --vae flux3_ae.safetensors \
#     --vae-format flux
# This script is the same launch line with local paths. Extra flags can be
# appended on the command line, e.g. ./scripts/run_flux3_klein.sh --vae-tiling
# ═══════════════════════════════════════════════════════════════════════════════

BASE="${HOME}/Local_AI"
SD_SERVER="$BASE/sdcpp/stable-diffusion.cpp/build/bin/sd-server"
DIFFUSION="$BASE/models/flux3klein/flux-3-image-klein-Q6_K.gguf"
LLM="$BASE/models/flux3klein/Qwen3-VL-4B-Instruct-Q6_K.gguf"
VAE="$BASE/models/flux3klein/flux3_ae.safetensors"
HOST=127.0.0.1
PORT=7860

for f in "$SD_SERVER" "$DIFFUSION" "$LLM" "$VAE"; do
    if [[ ! -f "$f" ]]; then
        echo "Missing: $f" >&2
        exit 1
    fi
done

echo "[$(date '+%H:%M:%S')] Starting FLUX.3 Image Klein (Metal) at http://$HOST:$PORT"
echo "  diffusion: $DIFFUSION"
echo "  llm/vision: $LLM"
echo "  vae: $VAE (format: flux)"
echo "  Auth: none — loopback only (no pairing code / OTP)"

exec "$SD_SERVER" \
    --listen-ip "$HOST" \
    --listen-port "$PORT" \
    --diffusion-model "$DIFFUSION" \
    --llm "$LLM" \
    --vae "$VAE" \
    --vae-format flux \
    "$@"
