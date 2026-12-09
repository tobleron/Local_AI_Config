# Local_AI_Config

Optimized **local llama.cpp** parameters and **Hermes CLI** custom tooling for my own hardware,
shared so others with the same hardware can copy proven settings instead of re-deriving them.

The goal is compact, focused documentation: the exact parameters that work on my devices, backed
by benchmark proof, plus the scripts I use to wire Hermes to a local endpoint. Hosts appear as
`<REMOTE_HOST>` / `<HOST>` and home paths as `${HOME}`; no passwords, keys or real addresses are included.

## Layout

| Folder | What's inside | Status |
|---|---|---|
| `desktop/` | Hardware resource inventory + optimized llama.cpp launch parameters with benchmark proof, per device. | `ryzen5700x-rtx3060/` populated (current menu models). |
| `laptop/` | Same, for laptop devices (Apple Silicon / MLX). | `macbook-air-m4-16gb/` populated (current `master.sh` menu models). |
| `hermes_cli_custom_config/` | Custom scripts + example config for connecting Hermes CLI to my local endpoint, and re-usable after a PC reset. | Ready. |

## Why this repo

- **Copy, don't re-tune.** If your hardware matches mine, clone the relevant `desktop/<device>` or
  `laptop/<device>` parameters and the benchmark numbers that justify them.
- **Disaster recovery.** After a PC reset I can re-clone this repo and restore my Hermes setup
  quickly instead of rebuilding it from memory.
- **Show the workflow.** Others can see how I run `hermes` against a self-hosted llama.cpp endpoint.

## Status / TODO

- [x] `desktop/ryzen5700x-rtx3060/` — hardware inventory, current menu models' optimized parameters, and benchmark docs (masked).
- [x] `laptop/macbook-air-m4-16gb/` — Apple M4 scripts, MLX/GGUF launchers, benchmark tooling and docs (masked).
- [ ] `desktop/` — add more devices / older models later if they return to the menu.
- [x] `hermes_cli_custom_config/` — scripts, masked example config, and restore/install docs.