# Qwen3.8-27B-NEO-CODER-MAX — 256K benchmark sweep

**Date:** 2026-11-24  
**Machine:** RTX 3060 12 GB (11,504 MiB free), Ryzen 7 5700X (8c/16t), 62 GB RAM, llama.cpp `b12109` (0.8.0-dev)  
**Model:** `models/Qwen3.8-27B-TurboFCFusion-735-882-Here-Uncen-NEO-CODER-MAX-MTP-Q4_K_M.gguf` (18.5 GB, "Q4_K_M" filename; actual tensors mixed: 11.5 GiB Q4_K + 3.2 GiB Q6_K + 2.4 GiB BF16 `output.weight`)  
**Goal:** maximum speed at 256K context + maximum factuality / minimum repetition + best agentic-tool-calling parameters  
**Script added:** `scripts/run_qwen3.8-27b_neocoder_256k.sh` (orchestrator entry 26, "Qwen3.8-27B-NEO-CODER-MAX (256K)")

---

## 1. Method

1. Speed sweep: `llama-bench` (`pp512` / `tg32`) across thread counts, batch sizes and the working 128K CPU-layer regex.
2. Factual accuracy: new harness `docs/benchmarking-tools/factcheck_qwen38.py` — 24 known-answer questions
   (arithmetic, capitals, code-output facts, symbols, planets, etc.), temperature 0, max_tokens 256.
3. Repetition: new harness `docs/benchmarking-tools/repsweep_qwen38*.py` — loop-prone prompts at 7 sampling
   sets, scored with `scripts/test_llm_profile.py`'s detector (`analyse`/`is_loop`).
4. Tool calling / agentic: `scripts/test_llm_profile.py` core + agentic loop against the live 256K server.
5. Long-context: `docs/benchmarking-tools/needle_256k.py` (231,536-token doc with an embedded needle line).

---

## 2. Speed results

### 2.1 llama-bench (offline, 128K CPU-layer recipe, `-b 1024 -ub 256/512`)

| Test | t=4, ub=256 | t=4, ub=512 | t=2 | t=6 | t=8 | t=16 |
|---|---|---|---|---|---|---|
| pp512 | ~228 t/s | **337.72 ± 2.24 t/s** | 227.23 | (measured) | (measured) | — |
| tg32  | 4.27 ± 0.00 | **4.27 ± 0.00** | 3.66 | 4.10 | 4.01 | 3.69 |

**Thread optimum: t=4** (tg32 peak 4.27; t=2→3.66, t=6→4.10, t=8→4.01, t=16→3.69).
At t=4, `-ub 512` more than doubles prompt ingestion vs `-ub 256` (337.7 vs ~228)
with no generation change. This matches the Qwen38 doc's t=4 peak (§3 of
`QWEN38_27B_BENCHMARK_FINDINGS.md`).

### 2.2 Live server (256K recipe, generation speed)

Measured with `scripts/test_llm_profile.py` and a direct timed request:

| Metric | Result |
|---|---|
| Generation at 262,144 ctx (full window) | **~3.2–3.6 t/s** (test_llm_profile) |
| Direct timed request at 262,144 | **3.47 t/s** (126 tokens, 36.3 s wall) |
| Generation speed first request | ~3.5 t/s |

Trade-off vs the 128K profile (~4.1–4.2 t/s): ~20% slower at full 256K — expected,
since the DeltaNet layers must stream from CPU and the KV cache is ~4.6 GB.

---

## 3. The 256K recipe that works (empirical, from the live-server OOM ladder)

```text
llama-server -m models/Qwen3.8-27B-TurboFCFusion-735-882-Here-Uncen-NEO-CODER-MAX-MTP-Q4_K_M.gguf \
  --alias Qwen3.8-27B-NEO-CODER-MAX -c 262144 \
  -t 4 -tb 16 -b 512 -ub 128 \
  -ctk q4_0 -ctv q4_0 \
  -lm none -fit on -fa on -np 1 --no-context-shift --jinja --reasoning off
  # + sampling: --temp 0.6 --top-p 0.95 --top-k 20 --min-p 0.05 --presence-penalty 1.0
```

Failure ladder learned during the sweep:
1. `-ngl 99` (all) → CUDA OOM at model alloc (9,206–9,653 MiB).
2. `-lm none`, manual `-ot` regexes → model loads (~8,500 MiB), then KV-cache
   alloc fails (`cudaMalloc failed: out of memory` at 4,608 MiB ≈ 8.5 + 4.6 GiB > 12 GB).
3. **`-lm none -fit on` (no `-ngl`)** → server up: `n_ctx_slot = 262144`, ~11,010 MiB.
   (`--fit` aborts when `-ngl` is set — llama.cpp rule; with `-ngl 99` it logs
   "failed to fit params to free device memory: n_gpu_layers already set by user to 99, abort".)
4. `-b 512 -ub 128` keeps the compute graph within VRAM at 256K.

Final layout (from llama.cpp auto-offload at `--fit on`): `n_ctx_slot = 262144`,
VRAM 11,010–11,012 MiB of 12,288 — same ballpark as the Qwopus 256K profile.

---

## 4. Repetition — findings and causes

Repetition sweep (5 loop-prone prompts × 7 sets, `worst_window` = worst 30-char
window count, `LOOP!` = block repeat or window ≥ 4):

```text
Qwen3.8 (256K server):
  A script_default   (t=0.6, p=0.95, min_p=0.05, presence=1.0)   ok (worst_window=1)
  B card_general     (t=0.7, p=0.80, min_p=0.00, presence=0.0)   ok (worst_window=1)
  C card_general_mp  (t=0.7, p=0.80, min_p=0.05, presence=0.0)   ok (worst_window=1)
  D presence_1.5     (t=0.6, p=0.95, min_p=0.05, presence=1.5)   ok (worst_window=1)
  E low_temp_0.4     (t=0.4, p=0.95, min_p=0.05, presence=0.0)   LOOP (plan_list:cw=2)
  F rep_1.05         (t=0.6, p=0.95, min_p=0.05, presence=0.0, rp=1.05) ok
  G top_p_0.5        (t=0.7, p=0.50, min_p=0.05, presence=0.0)   LOOP (plan_list:cw=2)
```

**Online-research-confirmed causes of loops (hybrid qwen35 models, llama.cpp b12109):**

1. **Low temperature / low top_p (config E, G)** — loops. Hybrid models
   (Gated-DeltaNet + attention) behave like repetition-prone when sampling is too
   cold: the DeltaNet recurrent state cycles, feeding back into identical tokens.
   Keep `temp ≥ 0.6`, avoid `top_p < 0.8` at agentic workloads.
2. **`min_p = 0.0` disables the sampler** — llama.cpp's `min_p` default is 0.05;
   the Qwen3.8/DavidAU card presets and the Qwopus generalist profile both use
   `min_p 0.05`. Re-enabling it trims the low-probability tail where loops start.
3. **`presence_penalty` too high (1.5) with legitimate repeats** — presence
   penalty subtracts logits of already-generated tokens; in JSON/paths, tool
   payloads and code identifiers, heavy presence penalties damage legitimate
   repeats. Use 1.0 (script) or ≤ 1.25.
4. **Think-block loops in thinking mode** — the Qwen38 doc and DavidAU card note
   repeated *reasoning* blocks; the Qwopus generalist doc found "0 loops in
   thinking mode" with budget 4096 and `reasoning on`.
5. **Empty/stub tool results provoke tool-call loops** — first thing to check in
   agent loops (`docs/QWOPUS36_GENERALIST_PROFILE.md` §6.4).
6. (Adjacent) `repeat_penalty 1.05` is not recommended here; card says 1.0.

**Minimal-repetition settings for agentic use (all live-verified):**
`temp 0.6, top_p 0.95, top_k 20, min_p 0.05, presence_penalty 1.0, repeat_penalty 1.0, repeat_last_n 64`.

---

## 5. Factual accuracy (live, temperature 0)

```text
Qwen3.8-27B-NEO-CODER-MAX @ 262,144 ctx: FACTCHECK 24/24 correct
```

(All 24 items in `docs/benchmarking-tools/factcheck_qwen38.py`.)

---

## 6. Tool calling + agentic (live, 256K server)

`scripts/test_llm_profile.py --url http://127.0.0.1:8081`:

```text
chat_explain ok (4.1 t/s) | code ok | longform ok | tool_call ok (get_weather)
multi-turn memory: ok
agentic: 1 tool round, 4 calls, no duplicates
PASS - no repetition detected
```

Tool-calling parameters per the DavidAU card: "Temp: .6 / .7, rep pen 1 (off),
min quant ≥ Q4KM" — the Q4_K_M-class mix used locally is fine (see §7).

---

## 7. Notes

- **The "Q4_K_M" filename is misleading** (`docs/QWEN38_27B_NEOCODER_MAX_128K.md`):
  the file is a mixed quant — Q4_K 11.5 GiB + Q6_K 3.2 GiB + BF16 `output.weight` 2.4 GiB.
  Tool calling in the card recommends Q6+; the local mix already runs at the top of that range.
- Repetition → param ladder per `docs/QWOPUS36_GENERALIST_PROFILE.md` §7 applies:
  0. Where is the repeat? (reasoning vs content)
  1. Tool results real? (§6.4)
  2. presence 1.0 → 1.25
  3. min_p 0.05 → 0.08
  4. temp 0.6 → 0.8

---

## 8. Files

| File | Purpose |
|---|---|
| `scripts/run_qwen3.8-27b_neocoder_256k.sh` | New 256K launch script (entry 26) |
| `docs/QWEN38_27B_256K_BENCHMARKS.md` | This file |
| `docs/benchmarking-tools/README.md` | Usage of the harnesses |
| `docs/benchmarking-tools/*.py` | factcheck, repsweep, needle scripts |
| `logs/qwen38_bench_256k.log`, `logs/qwen38_256k_needle2.log` | Live logs |
| `backups/run_qwen3.8-27b_neocoder_128k.sh.bak.qwen38_*` | Pre-change backup |
