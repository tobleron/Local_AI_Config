# Hermes3.6-35B-A3B Uncensored Genesis — Configuration & Findings Guide

> **Purpose:** everything needed to re-tune, re-verify, or roll back this model without
> re-deriving it from scratch. Every number below was measured on this machine, not copied
> from a model card.
>
> **Last verified:** 2026-10-20 · **Model:** Hermes3.6-35B-A3B-Uncensored-Genesis-APEX-Compact

---

## 1. TL;DR — Current Verified Configuration

File: `${HOME}/llama/scripts/run_hermes3.6-35b_a3b_128k.sh`
(orchestrator menu entry **6** in `${HOME}/llama/orchestrator.sh`)

| Setting | Value | Why |
|---|---|---|
| `-ctk` / `-ctv` | **`f16`** | 4-bit KV loses attention fidelity → hurts long-context extraction. f16 also avoids per-block V dequantization inside the CUDA flash-attn kernel (so it is not slower). |
| `--temp` | **`0.6`** | "Precise" temperature from both model cards. Knowledge extraction is a precise task. |
| `-b` / `-ub` | **`2048` / `512`** | Card values. Nearly doubles prompt-ingestion speed. |
| `--n-cpu-moe` | **`27`** | Moves 5 MoE layers onto the GPU. +11.7% prompt processing. |
| `--top-k` | `20` | Card value. |
| `--top-p` | `1.0` | Card value — *disabled* on purpose. See §9. |
| `--min-p` | `0.0` | Card value — *disabled* on purpose. See §9. |
| `--seed` | `42` | Card value → reproducible extractions. |
| `--presence-penalty` | `0.0` | Card value (disabled). |
| `--repeat-penalty` | `1.0` | Card value. **Keep at 1.0** — extraction must repeat entity names / keys verbatim. |
| `--reasoning` | `off` | Thinking OFF (user requirement). |
| `-c` | `131072` | 128K. Do **not** raise — see §5 and §8. |
| `--no-context-shift` | on | Fails loudly at the context limit instead of silently dropping the oldest text. |
| `--n-predict` | `16384` | Max reply length. **This is your reply cap — see §11.** |
| `-ngl` | `all` | |
| `-fa` | `auto` | Resolves to Flash Attention enabled. |
| `-np` | `1` | Single slot. |
| `--mmap` | on | |
| `--cache-ram` | `2048` | Tested 16384 → **no benefit**. See §10. |
| `--cache-reuse` | `256` | |
| `-fit` / `-fitt` | `on` / `1536` | Safety net. Understand §6 before touching VRAM. |
| `-t` / `-tb` | `16` / `16` | 8 physical cores, 16 threads. |

**Do NOT add** (do not exist in this build or are harmful here): `--spec-type draft-mtp`,
`--reasoning-effort`, `--reasoning-preserve`, `--override-kv qwen2moe.expert_used_count=int:8`.
See §13.

---

## 2. Hardware

```
GPU:  NVIDIA GeForce RTX 3060, 12288 MiB
      compute capability 8.6 = Ampere  (NOT Blackwell)
      usable device memory reported by llama.cpp: 11959 MiB
      free at --fit time:                       11664 MiB
      desktop (Xorg + cinnamon) consumes:         ~94 MiB
CPU:  AMD Ryzen 7 5700X — 8 cores / 16 threads, 32 MiB L3
      AVX2 + FMA + F16C, LLAMAFILE=1
RAM:  62 GiB total, ~55 GiB available
CUDA: 13.1
```

**The single most important hardware fact:** this is Ampere. There are **no FP4 tensor cores**.
Any NVFP4 quant will run emulated and slower — see §12.

---

## 3. The Model File — Identity

```
Path:  ${HOME}/llama/models/Hermes3.6-35B-A3B-Uncensored-Genesis-APEX-Compact.gguf
Size:  17,441,463,424 bytes (16.23 GiB)
```

GGUF metadata (all 45 keys dumped; the ones that matter):

| Key | Value |
|---|---|
| `general.architecture` | `qwen35moe` |
| `general.name` | `Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive` |
| `general.finetune` / `general.basename` | `3Ref` / `KL0.0764` |
| `general.file_type` | `15` (Q4_K - Medium), **4.02 BPW** |
| `general.size_label` / model params | `35B-A3B` / 34.66 B |
| `general.context_length` | **262144** (native) |
| `qwen35moe.block_count` | 40 |
| `qwen35moe.embedding_length` | 2048 |
| `qwen35moe.attention.head_count` | 16 |
| `qwen35moe.attention.head_count_kv` | 2 |
| `qwen35moe.attention.key_length` / `value_length` | 256 / 256 |
| `qwen35moe.expert_count` / `expert_used_count` | **256 / 8** |
| `qwen35moe.expert_feed_forward_length` | 512 |
| `qwen35moe.expert_shared_feed_forward_length` | 512 |
| `qwen35moe.full_attention_interval` | 4 → **10 attention layers, 30 recurrent (SSM) layers** |
| `qwen35moe.ssm.*` | conv_kernel 4, state_size 128, group_count 16, time_step_rank 32, inner_size 4096 |
| `qwen35moe.rope.freq_base` | 10000000 |
| `qwen35moe.rope.dimension_sections` | `[11, 11, 10, 0]` |
| rope scaling | `linear`, no factor (no YaRN needed at ≤256K) |
| tokenizer | gpt2 BPE, `pre=qwen35`, vocab 248320, eos `<|im_end|>` (248046) |
| `quantize.imatrix.file` | `Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive.imatrix` |
| `quantize.imatrix.dataset` | `groups_merged.txt`, 510 entries / 93 chunks |

Tensor type mix (mixed-precision imatrix "APEX" quant — higher quality than a flat 4-bit):
`f32 301 · f16 2 · q8_0 6 · q3_K 90 · q4_K 162 · q5_K 16 · q6_K 156`

### Embedded chat template
The GGUF carries the **older** `qwen3.6` jinja template (7,764 bytes). The current upstream
template (`qwen3.6-froggeric-qweefchief-v21.4`, 16,301 bytes) adds `tool_call_format: json`,
`auto_disable_thinking_with_tools`, `max_tool_arg_chars` and defaults `preserve_thinking` to true.
**The local file does not have the new template.** See §12.

---

## 4. The llama.cpp Build

```
Binary: ${HOME}/Local_AI/llama.cpp/build/bin/llama-server
Source: ${HOME}/llama/llama.cpp @ 0dedb9ef (2026-04-21)
Flags:  CUDA ARCHS = 860   (Ampere only — recompile needed for Blackwell)
        USE_GRAPHS=1  FA_ALL_QUANTS=1  REPACK=1  LLAMAFILE=1  PEER_MAX_BATCH_SIZE=128
```

Supported here: `GGML_TYPE_NVFP4` and `GGML_TYPE_MXFP4` exist in ggml, but see §12.
`--spec-type` accepts only `none|ngram-cache|ngram-simple|ngram-map-k|ngram-map-k4v|ngram-mod`.

---

## 5. Relationship to the HuggingFace Card

Reference card: `jan1k/Hermes3.6-35B-A3B-Uncensored-Genesis-NVFP4-GGUF`

**The card is about a different file than the one running here.**

| | Card | What runs here |
|---|---|---|
| File | jan1k NVFP4 GGUF (~20 GB) | local APEX-Compact **Q4_K_M** (16.23 GiB) |
| Quant | NVFP4 | Q4_K_M mixed imatrix |
| Chat template | v21.4 `chat_template.jinja` (16,301 B) | older embedded template (7,764 B) |
| Arch key for `expert_used_count` | `qwen2moe.*` (**wrong prefix**) | `qwen35moe.*` — already `8` |

### Which card recommendations transfer

**Transfer — sampling** (both cards agree):

| Preset | Temp | Top-K | Top-P | Min-P | Seed | Presence | Repeat |
|---|---|---|---|---|---|---|---|
| Coding / Precise (**Thinking ON**) | 0.6 | 20 | 1.0 | 0.0 | 42 | 0.0 | 1.0 / 1.05 |
| Creative / General (**Thinking OFF**) | 1.0 | 20 | 1.0 | 0.0 | 42 | 0.0 | 1.0 |
| Relaxed / Brainstorm (Thinking OFF) | 1.0 | 40 | 0.95 | 0.05 | 42 | 0.0 | 1.0 |

Upstream author (LuffyTheFox) adds for **Thinking OFF**: `temp 0.7, top_p 0.8, top_k 20, min_p 0.0`.

**This guide uses `temp 0.6` + thinking OFF.** That exact combination is *not* a published row —
it is a deliberate choice: extraction is a *precise* task, and 0.6 is the documented precise
temperature on both cards. Top-K 20 already bounds the tail, so temperature only sharpens the
head, which is what factual recall wants. `top_p 0.8` from the upstream non-thinking row was
**rejected** because it is aggressive truncation and contradicts the post-SVD guidance below.

**Transfer — runtime flags**: `--n-gpu-layers all`, `--flash-attn on`, `--cache-type-k f16`,
`--cache-type-v f16`, `--ctx-size 131072`, `--parallel 1`, `--batch-size 2048`,
`--ubatch-size 512`, `--seed 42`, and the reasoning flags.

**Do NOT transfer — NVFP4-specific**: see §12.

### Card flags that do not exist in this build

| Card flag | Status here | Substitute |
|---|---|---|
| `--reasoning-effort high` | **does not exist** | `--reasoning on` (sets `enable_thinking`) |
| `--reasoning-preserve` | **does not exist** | `--chat-template-kwargs '{"preserve_thinking":true}'` |
| `--spec-type draft-mtp` (+ `--spec-draft-n-max/-p-min`) | **does not exist** | `--spec-type ngram-cache` (self-speculation) |
| `--override-kv qwen2moe.expert_used_count=int:8` | **no-op** | nothing — GGUF already has 8 |
| `--chat-template-kwargs '{"enable_thinking":true}'` | deprecated warning | `--reasoning on` does this natively |

---

## 6. VRAM Budget — Compute It Before You Change Anything

### Measured buffers at the current config

| Buffer | MiB |
|---|---|
| CUDA0 model | **6538.18** |
| CUDA0 KV | **2560.00** |
| CUDA0 recurrent (SSM) state | **62.81** |
| CUDA0 compute | **515.00** |
| CUDA_Host compute | 264.02 |
| CPU_Mapped model | 10779.39 |
| **Total on GPU** | **9676** of 11959 usable (9942 incl. desktop) |

### Formula 1 — KV cache size

Only the **10 full-attention layers** (40 ÷ `full_attention_interval` 4) hold a KV cache.
The 30 SSM layers hold a fixed-size recurrent state, not a growing cache.

```
per token per attention layer = head_count_kv(2) x (key_length 256 + value_length 256) = 1024 elems
per token overall              = 1024 x 10 layers = 10,240 elems

bytes/token = 10,240 x (bits per element / 8)
   q4_0 -> 4.5 bits  ->  5,760 B/token  ->   720 MiB @ 131072 ctx   [MEASURED: 720.00]
   q8_0 -> 8.5 bits  -> 10,880 B/token  ->  1360 MiB @ 131072 ctx
   f16  -> 16  bits  -> 20,480 B/token  ->  2560 MiB @ 131072 ctx   [MEASURED: 2560.00]
```

### Formula 2 — MoE layers on the GPU

**330.00 MiB of VRAM per MoE layer moved from CPU to GPU.** (Exact: 5 layers = +1650.00 MiB,
6 layers = +1980.00 MiB — both measured to 2 decimals.)

```
VRAM_model(ncmoe) = 6538.18 + 330 x (27 - ncmoe)
```

### Formula 3 — compute buffer

`428.75 MiB` at `-b 1024 -ub 256` → `515.00 MiB` at `-b 2048 -ub 512`.

### The `--fit` target and the hard failure mode ⚠

```
--fit on  --fitt 1536      keep at least 1536 MiB of GPU memory free
```

- `-c` is set explicitly, so **`--fit` will never shrink your context.** (Source:
  `common/fit.cpp` — "context size set by user to N → no change".)
- `--n-cpu-moe` works by pushing **tensor buffer overrides** (`common/arg.cpp:2300`). If the
  projection misses the `--fit` target, `--fit` **throws and the server refuses to start** —
  it does *not* degrade gracefully. Error text: `tensor_buft_overrides already set by user, abort`.
- Therefore: if you add VRAM, **watch the startup log line**:
  `will leave <N> >= 1536 MiB of free device memory, no changes needed`
  If that line is missing or the number is below 1536, the server will not start.

### Working VRAM headroom calculator

```
usable GPU            = 11664 MiB   (measured at --fit time)
current usage         = 9675 MiB    (fit projection)
current free          = 1988 MiB    (i.e. 452 MiB above the 1536 target)

To move one more MoE layer to the GPU:  free -= 330 MiB
To go from q4_0 -> q8_0 KV:             free += 1200 MiB
To go from q8_0 -> f16 KV:              free += 1200 MiB
To go from f16 -> q4_0 KV:              free += 1840 MiB
To double batch/ubatch (2048/512 -> 4096/1024): free -= ~250 MiB (estimate, re-measure)
```

---

## 7. Measured Performance Baselines

Use these to judge any future change. All measured on this machine with the same scripts.

### Prompt processing — 4,891-token prompt, unique suffix each run (defeats the prompt cache)

| Config | Median | Wall time |
|---|---|---|
| **Original** (q4_0 KV, b1024/ub256, ncmoe 32) | 270.73 tok/s | 18.07 s |
| Stage 1 (f16 KV, b2048/ub512, ncmoe 32) | 461.43 tok/s | 10.61 s |
| Stage 1 (f16 KV, b2048/ub512, ncmoe 27) | 500.63 tok/s | 9.77 s |
| Stage 1 (f16 KV, b2048/ub512, ncmoe 26) | 514.21 tok/s | 9.51 s |

**Net vs. original: +84.9%**

### Generation

| Test | Original | Current |
|---|---|---|
| short extraction (92 tok) | 41.53 tok/s | ~44.6 tok/s |
| medium generation (400 tok) | 40.63 tok/s | 43.44 tok/s |
| long doc (4900 tok prompt, 179 tok out) | 38.85 tok/s | 44.59 tok/s |

Original had wild outliers (3.19 tok/s, 14.6 tok/s) from CPU contention; the current config is stable.

### WebUI-like growing chat (each turn appends to history)

```
turn 1: 5040 tok -> 10.01 s
turn 2: 5200 tok -> 10.63 s
turn 3: 5360 tok -> 10.73 s
turn 4: 5520 tok -> 10.70 s
turn 5: 5680 tok -> 11.02 s
total: 53.09 s for 5 turns
```

**Every turn reprocesses the whole history.** See §10 — this is architectural, not configurable.

---

## 8. Context: why 131072 and not 262144

- Model native context is **262144**. Upstream says "keep at least 128K context to preserve
  thinking capabilities" and "262K native (extendable to 1M with YaRN)".
- At 256K, f16 KV would need **5120 MiB** — impossible alongside the model on 12 GB.
- At 256K, q4_0 KV would need 1440 MiB — fits, but reintroduces the precision loss that §9
  exists to fix. Not a good trade.
- **Keep 131072 with f16 KV.** It is the sweet spot on this hardware.

---

## 9. Sampling Rationale (why each value)

- **`--top-p 1.0` and `--min-p 0.0` are deliberate, not oversights.** The card states the model is
  most stable when Top-P and Min-P are *disabled* after Marchenko–Pastur SVD noise-gate
  stabilization. Re-enabling truncation fights that. Keep both disabled.
- **`--temp 0.6`** — precise/extraction preset, see §5.
- **`--repeat-penalty 1.0`** — the card offers 1.05 for agentic use. **Do not raise it for
  extraction**: it would distort repeated entity names, keys, and identifiers, which extraction
  must reproduce verbatim. Use Top-K 20 to prevent loops instead.
- **`--seed 42`** — reproducible extractions.
- **`--presence-penalty 0.0`** — card value.

### Thinking mode
Thinking is **OFF** by choice. With `--reasoning off` the template renders an *empty* think
block. Verified via `POST /apply-template`:

```
<|im_start|>assistant\n<think>\n\n</think>\n\n
```

Consequences of thinking OFF:
- ✅ Faster, no hidden-truncation risk
- ✅ No Open WebUI "Continue" breakage (see §14)
- ⚠️ Slightly lower accuracy on hard multi-hop reasoning than thinking ON

If thinking is ever turned on:
- `--reasoning on` is required (not `--chat-template-kwargs`).
- `--reasoning-format deepseek` puts the reasoning in `reasoning_content`.
- **The Open WebUI patch must be generalized first** — see §14.
- `--reasoning-budget N` (0 = stop immediately, -1 = unlimited) is the only budget control here;
  `--reasoning-effort` does not exist.

---

## 10. The Hybrid-Model Problem (why WebUI chats feel slow)

This model has **30 recurrent (SSM) layers + 10 full-attention layers**. llama.cpp **cannot
restore a partial prefix for hybrid models**, so it re-processes the entire prompt every turn.
The server log says so verbatim:

```
slot update_slots: forcing full prompt re-processing due to lack of cache data
  (likely due to SWA or hybrid/recurrent memory,
   see https://github.com/ggml-org/llama.cpp/pull/13194#issuecomment-2868343055)
```

Consequences:
- A WebUI chat resends the whole conversation history **and** it is fully reprocessed.
- Real WebUI chats measured in the logs: **8,000–9,000 token prompts**, ~38 s each before this
  re-tune, ~17–19 s now.
- **Raising `--cache-ram` does not help.** Tested 2048 → 16384 MiB: 52.93 s vs 53.09 s for the
  same 5-turn benchmark — identical. The prompt cache still grows and evicts
  (`cache state: 4 prompts, 1167.210 MiB`) but the SSM state still forces a full re-process.
  **Leave `--cache-ram` at 2048.**

**Practical guidance:** start a fresh chat when switching documents rather than letting one
conversation grow for dozens of turns — every turn pays the full history cost.

---

## 11. Reply Length — where the 16384 cap comes from

`tools/server/server-task.cpp:265-268`:

```cpp
auto max_tokens  = json_value(data, "max_tokens", defaults.n_predict);
params.n_predict = json_value(data, "n_predict",
                    json_value(data, "max_completion_tokens", max_tokens));
```

- `defaults.n_predict` = the server's `--n-predict` = **16384**.
- If the request carries no limit → **16384 is used**.
- If the request carries `max_tokens` / `max_completion_tokens` → **the request wins**.

`/props` shows `n_predict: -1` in its `default_generation_settings` block — that is a generic
default readout, **not** the effective cap. Don't be misled by it.

**So: with Open WebUI sending no limit, replies are already capped at 16384 tokens.** The
`8192` figure exists only inside the Qwen3.6-specific patch (§14), which never applies to Hermes.

⚠️ **If you set "Max Response Length" in the WebUI's Advanced Parameters box, that overrides
16384.** Keep that box empty, or set it to 16384.

Is 16384 safe? Yes:
- It is what is running now, unchanged.
- ~9K chat + 16K reply ≈ 25K of 131072 context.
- `--no-context-shift` means an over-long request **errors loudly** rather than silently
  dropping the oldest content.

---

## 12. What We Tested and Rejected

| Attempt | Result | Verdict |
|---|---|---|
| **Switch to the card's NVFP4 model** | RTX 3060 is sm_86 (Ampere). `blackwell_mma_available()` (`ggml/src/ggml-cuda/common.cuh:334`) needs a compiled arch ≥ sm_100; this build is `ARCHS=860` → **no FP4 tensor cores**, so NVFP4 runs emulated and slower. It is also 20 GB vs 16.23 GiB → more VRAM pressure → more CPU MoE → slower. The repo is also self-deprecated ("separate `.scale`/`.input_scale` tensors that break LM Studio / Pelican") and points to a v4 release. | **Rejected** |
| `--override-kv qwen2moe.expert_used_count=int:8` | Wrong arch prefix (this model is `qwen35moe`). Unknown override keys are silently ignored (`llama-model-loader.cpp:399`). GGUF already has 8. | **No-op** |
| `--spec-type draft-mtp` + `--spec-draft-n-max/-p-min` | Not in this build. Only `none|ngram-cache|ngram-simple|ngram-map-k|ngram-map-k4v|ngram-mod`. | **Unavailable** |
| `--reasoning-effort high` | Flag does not exist in this build. | **Unavailable** |
| `--reasoning-preserve` | Flag does not exist. Template variable `preserve_thinking` is the equivalent, and the *local older template* only honours it when explicitly true. | **Unavailable** |
| `--chat-template-kwargs '{"enable_thinking":true}'` | Deprecated in this build — warns and tells you to use `--reasoning on`. | **Redundant** |
| `--cache-ram 16384` | 5-turn WebUI-style benchmark: 52.93 s (2048) vs 53.09 s (16384). Identical. Hybrid model cannot reuse the prefix. | **No benefit — reverted to 2048** |
| `--n-cpu-moe 26` | 514.21 tok/s vs 500.63 at 27 (+2.7%). But fit margin collapses to 1658 MiB — only **122 MiB above the 1536 target**. Any other GPU process at startup → server refuses to start. | **Rejected — too little margin** |
| `--n-cpu-moe 28` | Would leave ~2318 MiB free. Slower than 27. | **Not needed** |
| `--n-cpu-moe 32` (original) | 448.23 tok/s prompt processing vs 500.63 at 27. | **Superseded** |
| q4_0 → q8_0 KV | Would free 1200 MiB. But f16 fits comfortably and is strictly better for accuracy. | **f16 is better** |
| Dropping in the card's v21.4 `chat_template.jinja` | Different template version from the one the GGUF was built with. Would change tool-call format and thinking defaults. **Not tested.** Possible future work, but needs its own validation pass. | **Deferred** |
| `--chat-template-file chat_template.jinja` | Would override the GGUF's embedded template with a newer, incompatible-version template. | **Deferred** |

---

## 13. Open WebUI Findings

### It does **not** override model parameters

Two independent confirmations:

1. **Frontend:** Open WebUI's "Advanced Parameters" store initialises every field to `null`:
   ```
   {stream_response:null, stream_delta_chunk_size:null, compact_token_threshold:null,
    function_calling:null, reasoning_tags:null, seed:null, stop:null,
    temperature:null, reasoning_effort:null, logit_bias:null, max_tokens:null,
    top_k:null, top_p:null, min_p:null, frequency_penalty:null, presence_penalty:null,
    mirostat:null, mirostat_eta:null, mirostat_tau:null, repeat_last_n:null, tfs_z:null,
    repeat_penalty:null, ...}
   ```
2. **Database:** every row in the `chat` table has `params: null`.

→ WebUI requests carry **no sampling overrides**. The llama-server defaults (temp 0.6, top-k 20,
top-p 1.0, min-p 0.0, seed 42, n-predict 16384) apply identically in the UI and at `:8080`.

### The WebUI-specific patch does not cover Hermes

A small local patch to the web UI gates **everything** on
`'qwen3.6' in model.lower()`. The Hermes model id is
`Hermes3.6-35B-A3B-Uncensored-Genesis-APEX-Compact.gguf` — contains `3.6` but **not** `qwen3.6`.

What that costs today (thinking OFF):
- ✅ "Continue" button — **fine**. The prefill rejection only fires when `enable_thinking` is
  true (`tools/server/server-common.cpp:1085`:
  `Assistant response prefill is incompatible with enable_thinking`). With thinking off it is
  never triggered. The patch's CONTINUE branch is unnecessary for Hermes in this mode.
- ⚠️ **Reply length** — Hermes does not get the patch's `max_tokens = 8192` normalisation.
  This is *desired* here: you want 16384. Leave it.

**If you ever enable thinking on Hermes**, the patch MUST be generalised (the gate must also
match `hermes3.6`), or the "Continue" button returns HTTP 400.

### Why the WebUI still feels slower than `:8080`

Not parameters — **prompt size**:
- Direct `:8080` test: 84 / 50 / 4,896 token prompts.
- WebUI chats: **8,000–9,000 token prompts** (full history resent every turn), and the hybrid
  model forces a full re-process (§10).

---

## 14. Re-tuning Procedure (so you never have to re-derive this)

1. **Change one thing at a time.** Note it in this file.
2. **Restart** (the orchestrator's model menu does kill-and-restart; to restart just the model:
   ```bash
   PID=$(pgrep -f 'llama-server-cu''da' | head -1); kill $PID; sleep 6
   cd ${HOME}/llama && setsid nohup bash scripts/run_hermes3.6-35b_a3b_128k.sh \
       > logs/hermes36.log 2>&1 < /dev/null & disown
   ```
   ⚠️ Never `pkill -f llama-server-cuda` — the pattern can match your own shell's command line
   and kill your session. Use the PID form above.
3. **Check the startup log** — it must show all of:
   ```
   will leave <N> >= 1536 MiB of free device memory, no changes needed
   llama_context: n_ctx         = 131072
   llama_kv_cache:      CUDA0 KV buffer size =  2560.00 MiB
   ```
   If the `will leave` line is missing → the server aborted (see §6).
4. **Check VRAM**: `nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader`
5. **Benchmark**: `/tmp/bench_pp.py` (prompt processing) and `/tmp/bench_hermes.py` (generation).
   Compare against the baselines in §7.
6. **Functional check**: the Kepler / Rosetta extraction tests in §15.
7. **Update this document** with the new numbers, and keep the previous value in §12.

### Verify services after any restart
```bash
curl -s -o /dev/null -w 'llama:8080=%{http_code} ' http://127.0.0.1:8080/health
curl -s -o /dev/null -w 'webui:8082=%{http_code}\n' http://127.0.0.1:8082/health
```
(A helper service on another port may answer 404 on `/` and still be healthy.)

---

## 15. Functional Acceptance Test

Run after any change. Must return all facts, with no invention.

```bash
curl -s -X POST http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Hermes3.6-35B-A3B-Uncensored-Genesis-APEX-Compact.gguf",
       "messages":[{"role":"user","content":"Extract the factual claims as a JSON array of strings. Passage: \"The Rosetta probe launched in 2004, reached comet 67P in 2014, and deployed the Philae lander. Philae operated for about 60 hours before its battery depleted.\""}],
       "max_tokens":300}' | python3 -m json.tool
```

Expected (verified 2026-10-20):
```json
[
  "The Rosetta probe launched in 2004.",
  "The Rosetta probe reached comet 67P in 2014.",
  "The Rosetta probe deployed the Philae lander.",
  "Philae operated for about 60 hours.",
  "Philae's battery depleted after about 60 hours of operation."
]
```

Second check (Kepler passage) expects exactly 5 claims: 500 light-years, habitable zone,
discovered 2014, Kepler space telescope, 130-day orbit.

---

## 16. File & Service Inventory

| Item | Path |
|---|---|
| Run script | `${HOME}/llama/scripts/run_hermes3.6-35b_a3b_128k.sh` |
| Original backup | `${HOME}/llama/scripts/run_hermes3.6-35b_a3b_128k.sh.bak-stage1` |
| Stage-1 backup (f16+batch only, ncmoe 32) | `${HOME}/llama/scripts/run_hermes3.6-35b_a3b_128k.sh.bak-ncmoe32` |
| Model | `${HOME}/llama/models/Hermes3.6-35B-A3B-Uncensored-Genesis-APEX-Compact.gguf` |
| Server log | `${HOME}/llama/logs/hermes36.log` |
| ncmoe-27 log snapshot | `${HOME}/llama/logs/hermes36.ncmoe27.log` |
| Original-config log snapshot | `${HOME}/llama/logs/hermes36.orig.log` |
| Orchestrator | `${HOME}/llama/orchestrator.sh` (menu option **6**) |
| llama.cpp source | `${HOME}/llama/llama.cpp` @ `0dedb9ef` |
| llama.cpp binary | `${HOME}/Local_AI/llama.cpp/build/bin/llama-server` |

Benchmark scripts: small local prompt-processing and generation timers (not included).

---

## 17. Change Log

| Date | Change | Effect |
|---|---|---|
| 2026-10-20 | Baseline: q4_0 KV, temp 0.7, b1024/ub256, ncmoe 32 | 270.73 tok/s prompt, ~40.6 tok/s gen |
| 2026-10-20 | **KV q4_0 → f16** (accuracy) | prompt 270 → 461 tok/s; f16 attention fidelity |
| 2026-10-20 | **temp 0.7 → 0.6** (accuracy) | precise/extraction preset |
| 2026-10-20 | **b/ub 1024/256 → 2048/512** (speed) | included in the 461 tok/s figure |
| 2026-10-20 | **ncmoe 32 → 27** (speed) | prompt 461 → 500.63 tok/s (+8.5%); VRAM 8350 → 9942 MiB |
| 2026-10-20 | cache-ram 2048 → 16384 → **2048** | no effect either way (hybrid model) |
| 2026-10-20 | ncmoe 27 → 26 → **27** | +2.7% but only 122 MiB margin — reverted |

**Net result vs. the original configuration: prompt processing +84.9%, generation +7%, with
KV cache precision raised from 4-bit to 16-bit.**
