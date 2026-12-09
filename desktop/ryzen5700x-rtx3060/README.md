# server — Ryzen 7 5700X + RTX 3060 12 GB

Optimized local llama.cpp parameters for this machine, with benchmark proof. If your hardware
matches, copy the relevant `scripts/run_*.sh` and the numbers in `docs/` instead of re-tuning.

## Hardware

| Component | Spec |
|---|---|
| OS | Arch Linux (kernel 7.2.x) |
| CPU | AMD Ryzen 7 5700X — 8C/16T, ~4.66 GHz boost |
| RAM | 62 GiB DDR4 + 4 GiB swap |
| GPU | NVIDIA RTX 3060 12 GB (GA106, driver `nvidia`) |
| Disk | 910 GB **ext4**, LUKS-encrypted root |
| Engine | `engines/llama.cpp-qwen4` (b12969, commit `74e7f4465`) — **required** for Qwen4; default `engines/llama.cpp` (b12109) cannot load it |

> Note: earlier notes mentioned btrfs — the root is **ext4** now. The `btrfs-recovery` units are legacy.

## Menu mapping (current models only)

Source: `orchestrator.sh` `MODELS[]` (MODEL_COUNT 31). Image/video entries (6–10) are ComfyUI, not llama.cpp, so they're excluded here.

| # | Model (menu) | Script | Docs |
|---|---|---|---|
| 5 | Holo-3.1-4B-Q6_K (256K) | `run_holo-3.1-4b_256k.sh` | — |
| 15 | Qwopus Mini-Coder-Thinking (128K) | `run_qwopus3.6-35b_a3b_mini_128k_coder.sh` | QWOPUS36_GENERALIST_PROFILE, HERMES36_GENESIS_CONFIG_GUIDE |
| 16 | Qwopus Maxi-Creative (128K) | `run_qwopus3.6-35b_a3b_maxi_128k_creative.sh` | " |
| 17 | Qwopus Maxi-Coder-Thinking (128K) | `run_qwopus3.6-35b_a3b_maxi_128k_coder.sh` | " |
| 18 | Qwopus Maxi-Generalist (128K) ★ | `run_qwopus3.6-35b_a3b_maxi_128k_generalist.sh` | " |
| 19 | Qwopus Mini-Generalist (128K) ★ | `run_qwopus3.6-35b_a3b_mini_128k_generalist.sh` | " |
| 20 | Qwopus Maxi-Generalist-THINKING (128K) | `..._maxi_128k_generalist.sh` `THINKING=1` | " |
| 21 | Qwopus Mini-Generalist-THINKING (128K) | `..._mini_128k_generalist.sh` `THINKING=1` | " |
| 22 | Qwopus Maxi-Creative (256K) | `run_qwopus3.6-35b_a3b_maxi_256k_creative.sh` | QWOPUS_256K_HALLUCINATION_ASSESSMENT |
| 24 | Qwen3.8-27B-NEO-CODER-MAX (128K) | `run_qwen3.8-27b_neocoder_128k.sh` | QWEN38_27B_NEOCODER_MAX_128K, QWEN38_27B_BENCHMARK_FINDINGS |
| 25 | Qwen3.8-27B-NEO-CODER-MAX (64K) | `..._neocoder_128k.sh` `CTX_PROFILE=64k` | QWEN38_27B_256K_BENCHMARKS |
| 26 | Qwen3.8-27B-NEO-CODER-MAX (256K) | `run_qwen3.8-27b_neocoder_256k.sh` | " |
| 27 | Ternary-Bonsai-2.5-27B PTQ1_0 (256K) | `run_ternary-bonsai-2.5-27b_ptq1_256k.sh` | MODEL_FACTUALITY_RISK_RANKING |
| 28 | Spark-X2.6-4B Q8_0 (256K) | `run_spark-x2.6-4b_q8_256k.sh` | SPARK_X2.6_4B_Q4KM_BENCHMARKS |
| 29 | Spark-X2.6-4B Q4_K_M (128K) | `run_spark-x2.6-4b_q4km_128k.sh` | " |
| 30 | Spark-X2.6-4B Q4_K_M (256K) | `run_spark-x2.6-4b_q4km_256k.sh` | " |
| 31 | Qwen4-35B-A3B-Uncensored (256K + vision) | `run_qwen4-35b-a3b_openuncensored.sh` | QWEN4_35B_A3B_UNCENSORED |

★ = agent-optimized (Hermes-ready, non-repetitive). General docs: `LLAMA_CPP_FIXES.md`, `MAXIMUM_CONTEXT_GUIDE.md`, `MODELS.md`.

## Masking

- Hosts appear as `<REMOTE_HOST>` and home paths as `${HOME}`; `127.0.0.1`/`localhost` are kept as-is.
- No passwords, keys or real addresses are committed. Secrets belong in `~/.hermes/.env`, which is not in this repo.

## Not included yet (out of scope for this pass)

- Outdated models removed from the menu (Nanbeige, LFM2.5, Ternary PQ2, etc.) and their docs.
- ComfyUI image/video entries (6–10).
- `orchestrator.sh` itself (reference only), `models/` binaries, logs, backups.