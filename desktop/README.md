# desktop/ — hardware + optimized llama.cpp parameters

Per-device optimized llama.cpp configuration with benchmark proof. Copy a device folder if your
hardware matches; the numbers in `docs/` are measured on that machine.

## Devices

| Device | Hardware | Status |
|---|---|---|
| [`ryzen5700x-rtx3060/`](ryzen5700x-rtx3060/) | Ryzen 7 5700X · RTX 3060 12 GB · 62 GiB · ext4 · Arch | Populated (current menu models) |

## Scope of this pass

Only models **currently served in the `orchestrator.sh` menu** are included (MODEL_COUNT 31, text/llama.cpp entries). Outdated/removed models and their docs, ComfyUI image/video entries, and `orchestrator.sh` itself are excluded for now.

## Masking

Hosts are `<REMOTE_HOST>` and paths use `${HOME}`. No secrets. See each device README.