# Qwen3.8-27B NEO-CODER-MAX — Empirical Hardware Benchmark & Optimization Findings

**Date:** 2026-11-23  
**Target Machine:** `server`  
**Model:** `Qwen3.8-27B-TurboFCFusion-735-882-Here-Uncen-NEO-CODER-MAX-MTP-Q4_K_M.gguf` (~17.23 GiB)  
**Base Architecture:** Dense hybrid `qwen35` (48 recurrent Gated-DeltaNet layers + 16 full-attention layers)  
**Orchestrator Entries:**
* Menu Entry 24: `Qwen3.8-27B-NEO-CODER-MAX (128K)` — Full 128K context (~4.25 tok/s)
* Menu Entry 25: `Qwen3.8-27B-NEO-CODER-MAX (64K Balanced)` — 64K window, 14 DeltaNet layers on GPU (~4.70 tok/s)
* Menu Entry 26: `Qwen3.8-27B-NEO-CODER-MAX (256K)` — Full 256K context (~3.2–3.6 tok/s live); see [`QWEN38_27B_256K_BENCHMARKS.md`](QWEN38_27B_256K_BENCHMARKS.md)

The 32K measurements below are retained as benchmark evidence (the fastest
operating point) but **32K is not a deployed orchestrator entry**.

---

## 1. Hardware Environment

* **CPU:** AMD Ryzen 7 5700X (8 Zen 3 physical cores, 16 SMT threads, single CCD, 32 MB unified L3 cache).
* **RAM:** 64 GB DDR4-3200 (4 × 16 GB, dual-channel, ~42–45 GB/s real-world read bandwidth, 55 GB available).
* **GPU:** NVIDIA GeForce RTX 3060 12GB (GA106 Ampere, 3584 CUDA cores, 11,960 MiB usable VRAM, 360 GB/s bandwidth).
* **Storage:** NVMe PCIe SSD.
* **Inference Engine:** `llama.cpp` 0.8.0-dev (build 12109, commit `13ec8f614`).

---

## 2. Root Cause Analysis: The Initial ~3.36 tok/s Bottleneck

When tested initially at 94K–128K context, generation speed plateaued at **~3.36 tok/s**. The technical causes were:

1. **DDR4 Bandwidth Ceiling:**
   * At 128K context, the KV cache reserves ~2.45 GB of VRAM. Combined with `output.weight` (2.42 GB) and the 16 full-attention layers, only 8 DeltaNet layers could fit on the GPU.
   * The remaining **40 DeltaNet layers (~8.6 GB of weights)** stayed in system RAM and had to be streamed across DDR4 on every single token.
   * Real-world dual-channel DDR4-3200 throughput is ~45 GB/s. Reading 8.6 GB per token imposes a hard physical limit:
     $$8.6 \text{ GB} / 45 \text{ GB/s} \approx 0.19\text{s} \implies \sim 5.2 \text{ tok/s max}$$
2. **PCIe Ping-Pong Latency:**
   * Attention layers are located at indices 3, 7, 11, 15, ..., 63 (on GPU), while DeltaNet layers are on CPU.
   * Execution synchronizes back and forth between CUDA and host CPU **16 times per token**, adding round-trip transfer latency.
3. **Mmap Virtual Memory Paging Penalty:**
   * The original script used `-lm mmap`. With tensor buffer overrides (`-ot`), `llama.cpp` cannot use pinned host memory (`host_buffer_type`), adding page-fault overhead and TLB churn.

---

## 3. Empirical Benchmark Matrix (`llama-bench`)

All benchmarks were conducted directly on `server` with the GPU freed.

### A. Thread Count Sweep (Autoregressive Token Generation)

Testing thread counts during token decoding (`tg32`, `-p 0 -n 32`):

| Threads (`-t`) | Generation Speed | Variance | Impact |
| :---: | :---: | :---: | :--- |
| **2** | 3.52 tok/s | ± 0.00 | Under-saturating CPU memory pipelines |
| **3** | 4.05 tok/s | ± 0.00 | Near peak |
| **4** | **4.10 tok/s** | **± 0.00** | **PEAK THROUGHPUT** |
| **5** | 4.03 tok/s | ± 0.00 | Slight bus contention |
| **6** | 3.96 tok/s | ± 0.00 | Memory controller queue contention |
| **7** | 3.92 tok/s | ± 0.00 | Inter-core cache line bouncing |
| **8** | 3.88 tok/s | ± 0.00 | Original baseline (all physical cores) |
| **12** | 3.76 tok/s | ± 0.00 | SMT penalty |
| **16** | 3.61 tok/s | ± 0.00 | -12% drop due to hyperthread cache thrashing |

**Key Finding:** **4 threads is the sweet spot.** Because memory bandwidth (not compute) is the bottleneck, 4 worker threads fully saturate the dual-channel DDR4 read bus without creating read-queue collisions in the Ryzen memory controller.

### B. Batch Thread Count (Prompt Ingestion)

Testing batch prompt evaluation (`pp512`):
* `-tb 4`: 332.9 tok/s
* `-tb 8`: 335.6 tok/s
* **`-tb 16`: 335.7 tok/s**

**Key Finding:** For prompt ingestion, matrix compute benefits from all 16 SMT threads. Using decoupled thread flags (`-t 4` for generation, `-tb 16` for prompt batching) provides the best of both worlds.

### C. GPU Layer Offload Sweep (DeltaNet Layers on GPU)

Testing layer offloading using the optimal 4-thread configuration:

| GPU DeltaNet Layers | CPU DeltaNet Layers | GPU Model VRAM | Total VRAM @ 128K | Speed (`tg32`) | Notes |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **8** *(original)* | 40 | 7,730 MiB | 10,927 MiB | 4.09 tok/s | Baseline (~623 MiB headroom) |
| **9** | 39 | 7,936 MiB | 11,133 MiB | 4.17 tok/s | Adds `blk.8` (~417 MiB headroom) |
| **10** | 38 | 8,142 MiB | 11,339 MiB | **4.25 tok/s** | **Optimal for 128K** (~211 MiB headroom) |
| **11** | 37 | 8,348 MiB | 11,545 MiB | 4.33 tok/s | Dangerously tight at 128K (~5 MiB margin) |
| **12** | 36 | 8,554 MiB | 11,751 MiB | 4.41 tok/s | OOM risk at full 131K tokens |
| **14** *(64K ctx)* | 34 | 9,206 MiB | 11,100 MiB | **4.70 tok/s** | **+40% over original baseline** |
| **20** *(32K ctx)* | 28 | 10,510 MiB | 11,796 MiB | **5.41 tok/s** | **+61% over original baseline** |

---

## 4. Context Size vs Speed Trade-off

The KV cache size scales linearly with context length:
* **128K context (`q4_0`):** Requires **2,457 MiB** of VRAM. Forces 38 DeltaNet layers to remain on CPU. Capped at **~4.25 tok/s**.
* **64K context (`q4_0`):** Requires **1,305 MiB** of VRAM. Frees 1.15 GB, allowing 14 DeltaNet layers on GPU. Achieves **4.70 tok/s**.
* **32K context (`q4_0`):** Requires only **729 MiB** of VRAM. Frees 1.73 GB, allowing **20 DeltaNet layers on GPU** (only 28 on CPU). CPU memory traffic drops from 8.6 GB to 5.7 GB per token. Achieves **5.41 tok/s**!

---

## 5. Author Guidance & Recommended Sampling

From DavidAU's model card ([DavidAU/Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncen-NEO-CODER-MAX-MTP-GGUF](https://huggingface.co/DavidAU/Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncen-NEO-CODER-MAX-MTP-GGUF)):

* **Instruct Mode (Default, `THINKING=0`):**
  * `temp 0.7`, `top_p 0.80`, `top_k 20`, `min_p 0.0`, `presence_penalty 1.5`, `repeat_penalty 1.0`, `repeat_last_n 64`.
  * *Note:* The author explicitly recommends a higher `presence_penalty` (1.0 to 1.5) to break repetition loops without degrading code precision.
* **Thinking Mode (`THINKING=1`):**
  * `temp 1.0`, `top_p 0.95`, `top_k 20`, `min_p 0.0`, `presence_penalty 0.0`, `repeat_penalty 1.0`.
  * Passes `--reasoning on --reasoning-format auto --reasoning-effort medium`.

---

## 6. Deployed Configurations

### Profile A: Full 128K Context (Orchestrator Entry 24)
* **Script:** `scripts/run_qwen3.8-27b_neocoder_128k.sh`
* **Context:** 131,072 tokens
* **Layer Allocation:** 10 DeltaNet + 16 Attention + Output on GPU; 38 DeltaNet on CPU
* **Threading:** `-t 4 -tb 16`
* **Memory Mode:** `-lm none --cache-ram 8192`
* **Speed:** **4.25 tok/s** (Generation), **335+ tok/s** (Prompt eval)
* **VRAM Safety Margin:** ~211 MiB at exact 131,072 tokens

### Profile B: 64K Balanced (Orchestrator Entry 25)
* **Script:** `scripts/run_qwen3.8-27b_neocoder_128k.sh` (with `CTX_PROFILE=64k`)
* **Context:** 65,536 tokens
* **Layer Allocation:** 14 DeltaNet + 16 Attention + Output on GPU; 34 DeltaNet on CPU
* **Threading:** `-t 4 -tb 16`
* **Memory Mode:** `-lm none --cache-ram 8192`
* **Speed:** **~4.70 tok/s** benchmark, **4.42–4.49 tok/s** live during the 2026-11-25 session (Generation); **335+ tok/s** (Prompt eval) — the balanced point for a ≥64K Hermes-agent window
* **VRAM:** ~11,100 MiB total at 64K (~1.2 GB headroom under the 12,288 MiB card)

### Profile C: Full 256K (Orchestrator Entry 26)
* **Script:** `scripts/run_qwen3.8-27b_neocoder_256k.sh`
* **Context:** 262,144 tokens
* **Layer Allocation:** automatic (`-lm none -fit on`, no `-ngl`); llama.cpp fits the layers
* **Threading / batches:** `-t 4 -tb 16 -b 512 -ub 128`
* **KV cache:** `q4_0`
* **Speed:** **~3.2–3.6 tok/s** live (3.47 direct); **337.7 t/s** pp512 in llama-bench at `-ub 512`
* **VRAM:** ~11,010 MiB; factcheck **24/24**; needle passed at **231,536 tokens**
* **Details:** [`QWEN38_27B_256K_BENCHMARKS.md`](QWEN38_27B_256K_BENCHMARKS.md)
