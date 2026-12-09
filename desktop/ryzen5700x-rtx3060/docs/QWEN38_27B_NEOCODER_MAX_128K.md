# Qwen3.8-27B NEO-CODER-MAX — 128K on a 12 GiB RTX 3060

**Date:** 2026-11-23
**Status:** Empirically benchmarked and validated on hardware (server) on 2026-11-23.
**Empirical Benchmark Report:** See [`QWEN38_27B_BENCHMARK_FINDINGS.md`](QWEN38_27B_BENCHMARK_FINDINGS.md) for full thread & layer sweeps.
**Script:** `scripts/run_qwen3.8-27b_neocoder_128k.sh`
**Orchestrator entry:** 24 — `Qwen3.8-27B-NEO-CODER-MAX (128K)`
**Log:** `logs/qwen38_27b_neocoder.log`

---

## 1. Identity

| Property | Value |
|---|---|
| Local file | `models/Qwen3.8-27B-TurboFCFusion-735-882-Here-Uncen-NEO-CODER-MAX-MTP-Q4_K_M.gguf` |
| File size | 17.23 GiB |
| HF repo | `DavidAU/Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-NEO-CODER-MAX-MTP-GGUF` |
| Base model | `Qwen/Qwen3.8-27B` |
| Architecture | `qwen35` dense hybrid |
| Parameters | 27B class |
| Native context | 262,144 (256K) |
| Modality | Text in this profile (the card describes vision; no compatible mmproj is installed) |
| License | Apache-2.0 (per the card) |

The card describes the model as a multi-stage TURBO/Heretic merge tuned to cut
thinking-token counts, with NEO-CODER MAX coding data and a "DI-MATRIX"
dual-imatrix quant. The card's own MTP notes do **not** apply here because MTP
is disabled in this profile (see §6).

---

## 2. What the GGUF actually contains

The `Q4_K_M` in the filename is **not** an accurate description of the tensor
mix. Parsing the GGUF metadata directly gives:

| Tensor type | Approx. bytes |
|---|---:|
| Q4_K | 11,517 MiB |
| Q6_K | 3,248 MiB |
| Q8_0 | 430 MiB |
| BF16 | 2,425 MiB |
| F32 | 21 MiB |

The BF16 tensor is `output.weight` (5120 × 248320, 2425 MiB). The model card
says the output tensor is intentionally kept at 16-bit for quality, and that
this costs roughly 10–20% of file size. It is not a quantization mistake.

The GGUF also carries generic sampling metadata (`top_k=20`, `top_p=0.7`,
`temp=1.0`). Those are not the card's per-mode recommendations; the profile
follows the card's explicit non-thinking and thinking settings in §7.

Key metadata read from the GGUF:

| Key | Value |
|---|---|
| `qwen35.block_count` | 65 (64 main + 1 MTP) |
| `qwen35.context_length` | 262,144 |
| `qwen35.embedding_length` | 5120 |
| `qwen35.feed_forward_length` | 17,408 |
| `qwen35.attention.head_count` | 24 |
| `qwen35.attention.head_count_kv` | 4 |
| `qwen35.attention.key_length` / `value_length` | 256 / 256 |
| `qwen35.rope.dimension_count` | 64 |
| `qwen35.full_attention_interval` | 4 |
| `qwen35.ssm.conv_kernel` | 4 |
| `qwen35.ssm.state_size` | 128 |
| `qwen35.ssm.group_count` | 16 |
| `qwen35.ssm.time_step_rank` | 48 |
| `qwen35.ssm.inner_size` | 6,144 |
| `qwen35.nextn_predict_layers` | 1 |

### Layer layout

- **48 Gated-DeltaNet layers** — the majority; these hold no KV cache.
- **16 full-attention layers** — indices `3, 7, 11, ... 63` (every 4th layer).
- **1 MTP block** — index 64, 440.9 MiB, not loaded by this profile.

Only the 16 full-attention layers consume KV cache. This is what makes 128K
possible at all on a 12 GiB card.

### Per-layer sizes

| Layer kind | Sizes observed | Notes |
|---|---|---|
| DeltaNet | 205.8 / 240.6 MiB | 14 tensors per layer |
| Full attention | 199.7 / 222.9 MiB | 11 tensors per layer |
| MTP (block 64) | 440.9 MiB | excluded |

DeltaNet totals 10.46 GiB; the 16 attention layers total 3.30 GiB.

---

## 3. Target hardware

| Component | Specification |
|---|---|
| GPU | NVIDIA RTX 3060 12 GB (llama.cpp reports 11,908 MiB; ~11,504 MiB free before load) |
| CPU | Ryzen 7 5700X, 8 cores / 16 threads |
| RAM | 4 × 16 GB DDR4-3200, 62 GB usable |
| llama.cpp | build 12109, `0.8.0-dev`, commit `13ec8f614` |

---

## 4. Why 128K needs an offload recipe

KV cache per full-attention layer at 131,072 tokens:

```
4 KV heads × 256 dim × 2 (K+V) × bytes-per-element × 131072
```

| KV type | Bytes/token/layer | Per layer at 128K | 16 layers |
|---|---:|---:|---:|
| f16 | 4096 | 512 MiB | **8,192 MiB (8.0 GiB)** |
| q8_0 | 2176 | 272 MiB | **4,352 MiB (4.25 GiB)** |
| q4_0 | 1152 | 144 MiB | **2,304 MiB (2.25 GiB)** |

With only ~11.5 GiB of usable VRAM, f16 and q8_0 KV leave no room for a
27B-class model plus compute buffers. **q4_0 is the only KV type with
comfortable headroom at 128K on this card.** Flash attention (`-fa on`) is
required for quantized V cache, and the 256-wide head dimension is divisible
by the q4_0 block size, so the cache is valid.

`-np 1` is deliberate: it gives the single slot the full 131,072-token
sequence length. With `-np 2`, each slot would be capped at 65,536 tokens
(the KV pool is split between slots, not added).

---

## 5. The 128K offload recipe

### GPU placement

| Component | MiB |
|---|---:|
| `output.weight` (BF16) | 2,425 |
| 16 full-attention layers (3.30 GiB) | 3,381 |
| 8 DeltaNet layers: `0,1,2,4,5,6,10,13` (240.6 each) | 1,925 |
| **GPU weights total** | **7,731** |

### CPU placement

| Component | MiB |
|---|---:|
| 40 DeltaNet layers | 8,788 |
| `token_embd` | 682 |

`token_embd` is always kept on the CPU by llama.cpp for the input layer; it
costs one row read per token, not a full matrix multiply over the file.

### Full VRAM budget

| Component | MiB |
|---|---:|
| GPU weights | 7,731 |
| q4_0 KV at 131,072 | 2,304 |
| DeltaNet recurrent state | ~160 |
| Compute buffer at `-ub 256` | ~750–900 |
| **Estimated total** | **~10,945–11,095** |
| Usable VRAM | ~11,504 |
| **Headroom** | **~400–560** |

The compute-buffer estimate is calibrated from `logs/qwen3_14b.log`, which has
the same 5120 hidden / 17,408 FFN shape and measured a 378 MiB CUDA0 compute
buffer at `-ub 128`. `-ub 256` roughly doubles the activation workspace, hence
the 750–900 MiB range.

### Layer override

`-ngl 99` offloads everything, then `-ot` pulls back exactly 40 DeltaNet
layers:

```text
blk\.(8|9|12|14|16|17|18|20|21|22|24|25|26|28|29|30|32|33|34|36|37|38|40|41|42|44|45|46|48|49|50|52|53|54|56|57|58|60|61|62)\..*=CPU
```

A second override keeps the unloaded MTP block off the GPU:

```text
blk\.64\..*=CPU
```

The 16 attention layers are deliberately **not** matched: their KV cache is
2.25 GiB and belongs on the GPU. The 8 DeltaNet layers kept on GPU are drawn
from the 240.6 MiB size class (the largest DeltaNet size); the exact indices
within that class do not change the memory budget. A 9th layer adds 241 MiB
and leaves too little headroom.

### Launch flags

| Flag | Why |
|---|---|
| `-c 131072` | exact 128K, no more |
| `-ctk q4_0 -ctv q4_0` | safe KV type at 128K |
| `-fa on` | required for quantized V cache; also faster |
| `-ngl 99` | offload output + all layers, then override 40 to CPU |
| `-ot ...=CPU` | 40 DeltaNet layers + MTP block |
| `-np 1` | one slot; gives one request the full 131,072 tokens |
| `-b 1024 -ub 256` | keeps compute buffer ~750–900 MiB |
| `-lm mmap` | no 17 GiB pinned allocation; GGUF stays reclaimable |
| `--cache-ram 4096` | host-side prompt cache for long sessions |
| `--no-context-shift` | hard 128K ceiling; no silent position shifting |
| `--jinja` | use the embedded Qwen3.8 chat template |
| `--reasoning off` | default non-thinking mode |
| `--reasoning-format auto` | standard `<think` tag handling |
| `--n-predict 16384` | per-response cap, not a context change |

---

## 6. MTP is intentionally absent

The GGUF contains one MTP block:

| Tensor | Type | Shape |
|---|---|---|
| `blk.64.nextn.eh_proj.weight` | Q8_0 | 10240 × 5120 |
| `blk.64.nextn.enorm.weight` | F32 | 5120 |
| `blk.64.nextn.hnorm.weight` | F32 | 5120 |
| `blk.64.nextn.shared_head_norm.weight` | F32 | 5120 |

Block 64 totals **440.9 MiB**; the four `nextn.*` tensors above are only part
of it (the block also carries its own attention/FFN tensors).

Findings:

1. `--mtp` is a **download-only** feature in this build; it does not enable
   speculative decoding at runtime.
2. `--spec-type mtp` would load block 64 (+441 MiB) and create a second
   context, which does not fit the 128K budget.
3. This llama.cpp build rejects speculative decoding on hybrid `qwen35`
   contexts with `speculative decoding not supported by this context`
   (confirmed in prior logs).
4. The model card's MTP advice — keep temperature ≤ 1, keep repeat penalty at
   1.0, and expect >50% acceptance — is therefore moot for this profile.

The MTP suffix in the filename does not mean this profile uses MTP.

---

## 7. Sampling

Source: the DavidAU model card and the embedded Qwen3.8 chat template.

### Default: non-thinking (`THINKING=0`)

| Parameter | Value |
|---|---|
| temperature | 0.7 |
| top_p | 0.80 |
| top_k | 20 |
| min_p | 0.0 |
| presence_penalty | 1.5 |
| repeat_penalty | 1.0 |
| repeat_last_n | 64 |
| frequency_penalty | 0.0 |

### Thinking (`THINKING=1`)

| Parameter | Value |
|---|---|
| temperature | 1.0 |
| top_p | 0.95 |
| top_k | 20 |
| min_p | 0.0 |
| presence_penalty | 0.0 |
| repeat_penalty | 1.0 |
| repeat_last_n | 64 |
| frequency_penalty | 0.0 |
| reasoning | `--reasoning on --reasoning-format auto` |
| effort | `--reasoning-effort medium` (default; `xhigh`, `medium`, `low` supported) |

The card also lists a precise-coding thinking preset at temperature 0.6 /
top_p 0.95, and a tool-calling recommendation of temperature 0.6–0.7 with
repeat penalty 1.0 and at least a Q4_K_M-class quant. This file's mix meets
that quant bar. Override `TEMP` / `TOP_P` / `PRESENCE_PENALTY` to use the
coding or tool-calling presets.

### Template behavior

The embedded template accepts:

- `enable_thinking` — `--reasoning off` sets this to false.
- `reasoning_effort` — `xhigh`, `medium`, or `low`.
- `preserve_thinking` — defaults to true in the template.

The template defaults to thinking **on** and `xhigh`, so the profile must
explicitly pass `--reasoning off` for the non-thinking default.

---

## 8. Performance expectations — honest numbers

**The 10 tok/s target is not physically reachable.** The bottleneck is the
8.58 GiB of DeltaNet weights that remain on the CPU and must be read every
token.

```
8.58 GiB = 9.21 GB
DDR4-3200 dual-channel theoretical peak = 51.2 GB/s
Practical sustained bandwidth            = 45–50 GB/s
9.21 GB / 47 GB/s                        ≈ 0.196 s/token
```

| Scenario | Estimate |
|---|---:|
| Generation, CPU-bandwidth bound | **~4.9–5.6 tok/s** |
| Realistic planning number | **~5 tok/s** |
| 10 tok/s | **not achievable** |

Additional expectations:

- **Prefill is also CPU-bound.** A 100K-token prompt will take many minutes,
  not seconds. This profile is for long-context capacity, not fast ingestion.
- **First load is slow with `mmap`** because the CPU layers must be paged in.
  Subsequent runs benefit from the page cache.
- **One request at a time.** `-np 1` is deliberate.
- **q4_0 KV trades long-context fidelity for capacity.** This is the only way
  to reach 128K here.

If the actual compute buffer lands above ~900 MiB and the card OOMs:

1. Add layer `13` to `CPU_LAYER_RE` to free ~241 MiB.
2. Reduce `UBATCH_SIZE` to `128` to shrink the compute buffer.
3. As a last resort, reduce context, but that breaks the 128K requirement.

Do not add a 9th DeltaNet layer to the GPU without re-measuring; it leaves
only ~160 MiB of headroom in the current estimate.

---

## 9. Validation performed

No model was loaded, started, stopped, or benchmarked during this research.
The GPU was occupied by an unrelated Qwopus `llama-server` (11,218 MiB) at the
time.

Static checks completed:

- `bash -n scripts/run_qwen3.8-27b_neocoder_128k.sh` — pass.
- `bash -n orchestrator.sh` — pass.
- `LLAMA_BIN=/bin/echo` dry run, `THINKING=0` — pass; line contains
  `-c 131072`, `-ctk q4_0`, `-ctv q4_0`, `-fa on`, `-np 1`,
  `--no-context-shift`, and both `-ot` patterns.
- `LLAMA_BIN=/bin/echo` dry run, `THINKING=1` — pass; sampling switches to
  temp 1.0 / top_p 0.95 / presence 0.0 and adds
  `--reasoning on --reasoning-effort medium`.
- Regex audit — 40 CPU layers, zero overlap with the 16 attention layers,
  GPU DeltaNet set exactly `0,1,2,4,5,6,10,13`.

Runtime validation is the next step, once the GPU is free.

---

## 10. Usage

### From the orchestrator

Select entry **24**:

```text
Qwen3.8-27B-NEO-CODER-MAX (128K)
```

### Directly

```bash
# Default: non-thinking instruct mode
./scripts/run_qwen3.8-27b_neocoder_128k.sh

# Thinking mode
THINKING=1 ./scripts/run_qwen3.8-27b_neocoder_128k.sh

# Thinking with a different effort level
THINKING=1 REASONING_EFFORT=xhigh ./scripts/run_qwen3.8-27b_neocoder_128k.sh

# Different port
PORT=8081 ./scripts/run_qwen3.8-27b_neocoder_128k.sh
```

Common overrides: `MODEL_PATH`, `MODEL_NAME`, `HOST`, `PORT`, `CTX_SIZE`,
`KV_CACHE_TYPE`, `GPU_LAYERS`, `THREADS`, `TB_THREADS`, `BATCH_SIZE`,
`UBATCH_SIZE`, `LOAD_MODE`, `CACHE_RAM`, `THINKING`, `REASONING_EFFORT`,
`TEMP`, `TOP_P`, `TOP_K`, `MIN_P`, `PRESENCE_PENALTY`, `REPEAT_PENALTY`,
`REPEAT_LAST_N`, `FREQUENCY_PENALTY`, `N_PREDICT`, `SEED`, `CHAT_TEMPLATE`,
`LLAMA_BIN`.

The server starts on `127.0.0.1:8080` with alias
`Qwen3.8-27B-NEO-CODER-MAX`.

---

## 11. Known limitations

- **No vision.** The card describes image-text-to-text, but this setup has no
  validated mmproj for the model. Text only.
- **No MTP / speculative decoding.** See §6.
- **Slow prefill and ~5 tok/s generation.** See §8.
- **One concurrent request.** `-np 1`.
- **Hard 128K ceiling.** `--no-context-shift` means no automatic sliding; a
  request that exceeds the window will fail or truncate rather than shift.
- **q4_0 KV quality loss** at extreme context compared with f16/q8_0.
- **The filename is misleading.** It says `Q4_K_M`; the tensors are a mixed
  quant dominated by Q4_K with Q6_K and a BF16 output. Do not use the filename
  to infer memory or quality.
- **The model card is not a llama.cpp benchmark.** Its throughput claims are
  from a 5090 on Windows 11 in LMStudio, with MTP for the highest numbers, and
  do not transfer to this setup.

---

## 12. Related files

- `scripts/run_qwen3.8-27b_neocoder_128k.sh` — launch script.
- `orchestrator.sh` — entry 24, `MODEL_COUNT=24`.
- `docs/MAXIMUM_CONTEXT_GUIDE.md` — general long-context KV/offload guidance.
- `docs/HERMES_QWOPUS_STABILITY_OPTIMIZATION.md` — MTP/speculation and batch
  findings on the same llama.cpp build.
- `docs/GRANITE_MAX_CONTEXT.md` — q8_0/q4_0 KV tradeoffs.
- `logs/qwen3_14b.log` — compute-buffer calibration for the same
  5120/17,408 dense shape.

---

## 13. Sources

- Model card: [DavidAU/Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-NEO-CODER-MAX-MTP-GGUF](https://huggingface.co/DavidAU/Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-NEO-CODER-MAX-MTP-GGUF)
- Base model: [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)
- GGUF metadata and tensor inventory: parsed directly from the local file,
  2026-11-23.
- Runtime: llama.cpp build 12109 (`0.8.0-dev`, commit `13ec8f614`).
