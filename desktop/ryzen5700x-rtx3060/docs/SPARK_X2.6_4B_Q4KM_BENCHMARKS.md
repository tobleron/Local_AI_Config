# Spark-X2.6-4B-uncensored (Q4_K_M) — 128K / 256K tuning & benchmark findings

**Date:** 2026-12-05
**Machine:** RTX 3060 12 GB (11,959 MiB total), Ryzen 7 5700X (8c/16t), 62 GB RAM,
llama.cpp `b12109` (0.8.0-dev, commit `13ec8f614`)
**Model:** `models/Spark-X2.6-4B-uncensored.Q4_K_M.gguf` (2.42 GiB, 4.11 B params,
arch `spark2_5`, XHToken Spark-X2.6-4B, apache-2.0, heretic/abliterated)
**Scripts:** `scripts/run_spark-x2.6-4b_q4km_128k.sh` (orchestrator entry 29),
`scripts/run_spark-x2.6-4b_q4km_256k.sh` (entry 30) — grouped as one menu model
with **2 variants** (same `Q4_K_M.gguf` basename → `model_group_key` groups them).
**Goal:** fastest *accurate* profile at 128K and 256K, and fix the two faults seen
in the first live session.

---

## 1. What went wrong in the first session

From `logs/spark_4b_q4km_256k.log` (the original run, before tuning):

### 1.1 `reasoning_effort: "xhigh"` → HTTP 400 (lines 16–18)

```text
Error: Jinja Exception: Unexpected reasoning effort xhigh.
Supported types are high (default) and low.
{"error":{"code":400,"message":"Unable to generate parser for this template.
Automatic parser generation failed ..."}}
```

The client (Open WebUI) sent `reasoning_effort: "xhigh"`. The embedded Spark2.5
chat template only accepts `high`/`low` and calls `raise_exception(...)` for
anything else, so llama.cpp's automatic reasoning-parser generation failed and the
first three requests returned **400**. (Later requests happened to omit the field
and succeeded.)

### 1.2 Unbounded thinking → truncated reasoning

The server ran with `--reasoning-budget -1` (unrestricted) but a finite
`--n-predict 16384`. A long thinking trace consumed the **entire** output budget
and was cut mid-thought — the original session's task 5310 generated exactly
**16384 tokens** and never produced an answer. This is the "reason truncated"
symptom.

---

## 2. Method

All speed numbers are offline `llama-bench` on the **main** build (the one the
server uses), model `Q4_K_M`, `-ngl 99 -fa on`, `-b 4096`, `-p 2048 -n 128`,
`-d 8192` (mid-context depth), `-r 2..3`. Only the levers that could plausibly
change speed/accuracy on this GPU were swept: ubatch, KV cache type, thread count,
flash-attention. No live model was benchmarked while the user's other model was
loaded; the server was stopped first, then restored.

---

## 3. Speed results (pp = prompt processing, tg = token generation)

### 3.1 Ubatch sweep (KV q8_0, t8, fa on)

| ubatch | pp2048 @ d8192 (t/s) | tg128 @ d8192 (t/s) |
|---|---|---|
| 2048 | **3039.45 ± 4.94** | **87.49 ± 0.07** |
| 4096 | 3029.75 ± 1.98 | 87.35 ± 0.05 |
| 8192 | 3019.29 ± 3.84 | 87.26 ± 0.06 |

**Finding:** already saturated at ub=2048 (≤0.7% spread). Keep `-ub 2048`
(no memory cost, no change needed).

### 3.2 KV cache type (ub2048, t8, fa on)

| type_k / type_v | pp (t/s) | tg (t/s) |
|---|---|---|
| q8_0 / q8_0 | 3014.53 ± 4.87 | 87.18 ± 0.07 |
| q8_0 / f16  | 3089.72 ± 5.64 | 79.42 ± 0.05 |
| f16 / q8_0  | 3054.65 ± 5.42 | 79.40 ± 0.05 |
| **f16 / f16** | **3135.50 ± 7.44** | **91.11 ± 0.07** |

**Finding (counter-intuitive):** on this build/hardware **f16 KV is both faster
and more accurate than q8_0** — there is no KV dequant cost, and f16 is lossless.
Mixed K/V types are *slower* than either pure type. The `state_read_data:
incompatible ... rotation` lines are harmless llama-bench state-reuse warnings
between different KV configs, not failures.

### 3.3 Thread count (f16 KV, ub2048, fa on)

| threads | pp (t/s) | tg (t/s) |
|---|---|---|
| 8  | 3158.16 ± 4.29 | 91.27 ± 0.06 |
| 12 | 3158.13 ± 1.26 | 91.24 ± 0.08 |
| 16 | 3153.23 ± 1.62 | 91.23 ± 0.08 |

**Finding:** fully GPU-bound — threads are irrelevant. Keep `-t 8 -tb 16`
(matches the 8-core CPU).

### 3.4 Flash attention (f16 KV, ub2048, t8)

| fa | pp (t/s) | tg (t/s) |
|---|---|---|
| **on**  | **3151.96 ± 0.87** | **91.25 ± 0.07** |
| off | 1689.59 ± 1.36 | 69.56 ± 0.08 |

**Finding:** `-fa on` is essential (~1.9× pp, ~1.3× tg). Keep it on.

---

## 4. VRAM / fit (live, 12 GiB card)

| Variant | KV | VRAM used | Free |
|---|---|---|---|
| 128K | f16 | ~8,388 MiB | ~3,573 MiB |
| 256K | q8_0 | ~9,986 MiB | ~1,975 MiB |

- **128K → f16 KV** fits with ~3.5 GiB headroom and is the fastest+accurate choice.
- **256K → q8_0 KV** is required: f16 KV @256K is ~9.0 GiB and will **not** fit
  beside the 2.42 GiB weights on a 12 GiB card. q8_0 (~4.76 GiB) fits at ~10 GiB total.

KV math (9 full-attention layers scale with context; 27 SWA layers cap at 512):
per token/layer = 4 KV heads × (256 K + 256 V) = 512 elems → f16 4096 B, q8_0 2176 B.

---

## 5. Final parameters (what the scripts now use)

Common to both variants:

```text
-ngl all  -fa on  -np 1  --no-context-shift  -lm mmap  --cache-ram 2048
-t 8 -tb 16  -b 4096 -ub 2048
--jinja  --chat-template-file models/chat_template_spark2_5.jinja
--reasoning on  --reasoning-format auto  --reasoning-effort high
--reasoning-budget 4096
--reasoning-budget-message "OK, I've thought long enough. Let's answer."
--n-predict 16384
# sampling (model-author defaults): temp 1.0 top_p 0.95 top_k 0 min_p 0.0
#                                    presence 0.0 repeat 1.0 (last_n 64) freq 0.0
```

Per-variant difference:

| Variant | `-c` | KV (`-ctk/-ctv`) | Why |
|---|---|---|---|
| 128K (`entry 29`) | 131072 | **f16** | fastest + lossless, fits (~8.4 GiB) |
| 256K (`entry 30`) | 262144 | **q8_0** | f16 won't fit; q8_0 near-lossless, fits (~10 GiB) |

Native context is 1,048,576, so **no YaRN / rope scaling** is used at either size.

---

## 6. Fixes applied

1. **Patched chat template** — `models/chat_template_spark2_5.jinja` (copy of the
   embedded GGUF template). The effort check now maps any unsupported value
   (e.g. `xhigh`) to `high` instead of `raise_exception`:

   ```jinja
   {%- set resolved_reasoning_effort = reasoning_effort|default('high') %}
   {%- if resolved_reasoning_effort not in ('high', 'low') %}
       {%- set resolved_reasoning_effort = 'high' %}
   {%- endif %}
   ```

   Verified live: a request with `reasoning_effort:"xhigh"` now returns **HTTP 200**
   (was 400). Works on the main 0.8.0 build, which lacks the Prism build's
   `--reasoning-effort-allow/-fallback` flags.

2. **Bounded reasoning budget** — `REASONING_BUDGET` default changed from `-1`
   (unrestricted) to **4096**, plus `--reasoning-budget-message`. Thinking can no
   longer consume the whole `--n-predict` budget and get truncated; the model is
   forced to close its reasoning and answer. (The main build has
   `--reasoning-budget`/`-message` but not `--reasoning-max-tokens-floor`; 4096
   thinking + 16384 output leaves ample answer room.)

3. **KV choice per variant** — 128K f16 (speed+accuracy), 256K q8_0 (fit), per §3–4.

All three are env-overridable (`KV_CACHE_TYPE`, `REASONING_BUDGET`,
`REASONING_BUDGET_MESSAGE`, `REASONING_EFFORT`, `CHAT_TEMPLATE`).

---

## 7. Files

| File | Purpose |
|---|---|
| `scripts/run_spark-x2.6-4b_q4km_128k.sh` | 128K launch script (entry 29, f16 KV) |
| `scripts/run_spark-x2.6-4b_q4km_256k.sh` | 256K launch script (entry 30, q8_0 KV) |
| `models/chat_template_spark2_5.jinja` | Patched template (xhigh→high) |
| `orchestrator.sh` | Entries 29/30, `MODEL_COUNT=30` |
| `docs/SPARK_X2.6_4B_Q4KM_BENCHMARKS.md` | This file |
| `logs/spark_4b_q4km_256k.log` | Original-session log (the 400 + truncation evidence) |