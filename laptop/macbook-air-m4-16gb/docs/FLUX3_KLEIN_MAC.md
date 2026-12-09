# FLUX.3 Image Klein on the M4 / 16 GB Mac

**Date:** 2026-11-26 · **Source:** measured on an x86 box with an RTX 3060, then rebuilt for Apple Silicon.

## What was retrieved

Model files go in `models/flux3klein/`:

| File | Size | Role |
|---|---:|---|
| `flux-3-image-klein-Q6_K.gguf` | 4.6 G | diffusion transformer |
| `flux3_ae.safetensors` | 321 M | VAE (`--vae-format flux`) |
| `Qwen3-VL-4B-Instruct-Q6_K.gguf` | 3.1 G | text/vision encoder |

≈8 GB on disk and in unified memory — fits a 16 GB Mac with headroom.

## Engine

`sdcpp/stable-diffusion.cpp` was cloned from GitHub at **commit `77b72a2`** and
built locally with:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DSD_METAL=ON \
      -DSD_BUILD_EXAMPLES=ON -DSD_SERVER_BUILD_FRONTEND=ON -DSD_CUDA=OFF
cmake --build build --config Release -j8 --target sd-cli sd-server
```

The CUDA/Vulkan build uses the same source; on Apple
Silicon we use the Metal backend (`SD_METAL=ON`) instead. The bundled sd.cpp
web UI is compiled in (`HAVE_INDEX_HTML`), so `sd-server` serves a UI at
`http://127.0.0.1:7860`.

Launcher: `scripts/run_flux3_klein.sh` (menu option **5** in `master.sh`). It is
the same command line as the Linux launcher, with local paths:

```bash
sd-server --listen-ip 127.0.0.1 --listen-port 7860 \
  --diffusion-model models/flux3klein/flux-3-image-klein-Q6_K.gguf \
  --llm models/flux3klein/Qwen3-VL-4B-Instruct-Q6_K.gguf \
  --vae models/flux3klein/flux3_ae.safetensors --vae-format flux
```

## Exposure

`sd-server` binds to `127.0.0.1:7860` here: loopback only, and the bundled web UI
has no authentication of its own. Keep it that way, or put an authenticating
proxy in front of it before you let anything else on your network reach it.
Nothing is forwarded off the machine.

## Image editing (verified)

sd.cpp's own docs list **FLUX.3 Image Klein / Klein Base** as supported editing
models with the auto-selected `flux2` reference preset; the running server
advertises `ref_images`, `init_image`, `mask_image` and `img2img` as available
features (`/sdcpp/v1/models/status` → `effective_features`).

- CLI: add `-r <image>` (repeat up to 10 times) to the `sd-cli` command.
- Web UI at `http://127.0.0.1:7860`: use the **Reference Images** input.
- API: `POST /sdcpp/v1/img_gen` with `ref_images: ["data:image/png;base64,..."]`
  (async job — poll the returned `poll_url`), or `POST /sdapi/v1/txt2img`
  with `extra_images`, or `/sdapi/v1/img2img` with `init_images` / `mask`.
- Recommended sampling from `docs/flux3.md`: **16 steps, CFG 1.0, euler**.
  A quick 8-step, 512×512 reference edit was verified end-to-end here in
  ~4.8 minutes (reference images add a VLM pass over plain text-to-image).

## Operational rules

- Image and text models must not run concurrently on 16 GB unified memory.
  The `master.sh` launcher stops the running llama-server before starting images.
- `master.sh` recognises `sd-server` in its process pattern, so `k` (kill all)
  and switching models stop the image engine correctly.
