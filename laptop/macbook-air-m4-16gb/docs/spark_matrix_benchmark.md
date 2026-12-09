# Spark X2.6-4B — full GGUF vs MLX context matrix benchmark

**Date:** 2026-12-03
**Hardware:** Apple MacBook Air M4 (4P+6E, 16 GB unified memory, fanless), Metal
**Harness:** `benchmark_scripts/spark_matrix_benchmark.py`
**Raw results:** `benchmark_scripts/results/spark_matrix_*.json`
**Logs:** `benchmark_scripts/logs/matrix_*.txt`, `benchmark_scripts/logs/matrix_*.log`

---

## 1. Scope — what was compared

Six launchable profiles, all driven through the exact scripts that `master.sh`
points at (`scripts/run_spark_x26_4b_*.sh`):

| Key | Profile | Engine | Model weights | KV |
|---|---|---|---|---|
| `gguf64` | Spark-X2.6-4B-64K-Q8 | llama.cpp `llama-server` | `Q4_K_M` GGUF (2.48 GiB) | q8_0 |
| `gguf128` | Spark-X2.6-4B-128K-Q8 | llama.cpp `llama-server` | same GGUF | q8_0 |
| `gguf256` | Spark-X2.6-4B-256K-Q4 | llama.cpp `llama-server` | same GGUF | q4_0 |
| `mlx64` | Spark-MLX-CTX-64K | `spark-mlx-server` (Spark-MLX-LLM, native MLX fallback) | `xunlinkx` oQ4e mixed 4/6/8-bit (~2.5 GiB) | model precision |
| `mlx128` | Spark-MLX-CTX-128K | same | same weights (symlink) | model precision |
| `mlx256` | Spark-MLX-CTX-256K | same | same weights (symlink) | model precision |

**Important:** the two engines do **not** load identical weights. GGUF is
`Q4_K_M`; MLX is `oQ4e` (4-bit base + 6-bit QKV/down + 8-bit `g_proj`). So this
is a *profile* comparison, not a pure quantization-codec comparison. `CTX`
changes KV retention, not the weights and not the prompt length.

A new script `scripts/run_spark_x26_4b_64k_q8.sh` was added and registered in
`master.sh` to complete the GGUF 64K slot.

---

## 2. Method

For each profile: stop all model processes → launch its script → wait for
`/health` + `/v1/models` → measure → stop.

- **Factuality:** 10 known-answer questions, substring scoring.
- **Reasoning:** 4 questions (bat-and-ball, number sequence, machines/widgets,
  syllogism validity).
- **Stability:** first 3 factual questions repeated 3×; byte-identical answer
  after normalization = stable.
- **Speed:** streaming chat completions, 220-token long deterministic output
  ("count 1..160"), two prompt lengths (~36 tokens and ~1,240 tokens). Reported:
  TTFT, steady decode tok/s, end-to-end tok/s.
  - `reasoning_effort: none` is sent on every speed request so both engines
    generate only final answer tokens (llama.cpp otherwise streams thinking as
    `reasoning_content` — an earlier run without this control inflated GGUF's
    token count and produced misleading numbers).
  - Both `content` and `reasoning_content` deltas are counted, so no generated
    token is silently dropped.
- **Memory:** RSS of the launcher process tree (idle and under load).
- **Load time:** launch → healthy `/v1/models`.

Quality/stability were measured at request `temperature=0` (greedy) and
independently re-checked at the scripts' configured `temperature=1.0` for GGUF
— identical scores. Cross-check throughput used `llama-bench` (pp512/tg128,
r=3, t=4, ngl99, flash-attn, mmap+mlock) and
`Spark-MLX-LLM/example/benchmark.py` (prefill/decode, runs=3).

---

## 3. Results — quality & stability

| Profile | Factuality | Reasoning (thinking on) | Reasoning (thinking off) | Stability |
|---|---:|---:|---:|---:|
| gguf64 | 10/10 | 4/4 | 4/4 (temp=1 recheck) | 3/3 |
| gguf128 | 10/10 | 4/4 | — | 3/3 |
| gguf256 | 10/10 | 4/4 | — | 3/3 |
| mlx64 | 10/10 | **4/4** | **2/4** | 3/3 |
| mlx128 | 10/10 | **4/4** | **2/4** | 3/3 |
| mlx256 | 10/10 | **4/4** | **2/4** | 3/3 |

**Decisive finding:** MLX with `--no-thinking` answered the number-sequence
question `36` (correct `42`) and the syllogism `yes` (correct `no`). With
`--thinking --reasoning-effort high` it answered both correctly on all three
context variants. Factuality (10/10) and stability (3/3) were unaffected by
thinking. This matches the model's own `chat_template.jinja`
(`enable_thinking=true`, `reasoning_effort=high` defaults).

**Action taken:** the three MLX scripts now default to thinking ON, with
`THINKING=0` as an explicit speed override.

---

## 4. Results — speed & memory

Streaming, no-thinking, 220 output tokens. `decode` = steady-state generation
tok/s; `long decode` = same decode with a ~1,240-token prompt; `e2e` counts TTFT.

| Profile | Load (s) | RSS idle (MB) | RSS load (MB) | Short decode (tok/s) | Long decode (tok/s) | Short e2e (tok/s) | Long e2e (tok/s) | TTFT short / long (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gguf64 | 1.0 | 3,913 | 4,010 | 27.7 | 20.9 | 27.0 | 12.8 | 0.23 / 6.70 |
| gguf128 | 1.0 | 5,142 | 5,240 | 20.2 | 19.2 | 19.8 | 11.7 | 0.26 / 7.34 |
| gguf256 | 1.0 | 5,262 | 5,322 | 19.4 | 20.1 | 19.0 | 11.9 | 0.26 / 7.57 |
| mlx64 | 1.1 | ~2,813¹ | 2,843 | 22.8 | 22.8 | 19.8 | 13.5 | 1.45 / 6.70 |
| mlx128 | 1.4 | 2,813 | 2,843 | 23.8 | 24.1 | 23.0 | 14.2 | 0.34 / 6.40 |
| mlx256 | 1.3 | 2,813 | 2,843 | 24.7 | 24.4 | 23.7 | 14.4 | 0.37 / 6.24 |

¹ MLX uses lazy weight materialization; the very first post-load RSS sample can
be low (~420 MB). The reliable figure is the under-load / warmed value ~2,813 MB.

**Thermal caveat (important):** this is a fanless M4 Air. Repeated load made
GGUF decode drift from ~28 → ~19 tok/s and MLX native `benchmark.py` drift from
~28 → ~21 tok/s across runs; `llama-bench` itself measured tg128 23.65 ± 0.56
(q8_0) and 23.12 ± 0.75 (q4_0), with pp512 293 ± 72 / 213 ± 3 (high spread =
thermal). Treat **20–28 tok/s** as the honest steady range for either engine,
not a single exact number. No engine shows a durable 3× advantage.

**Native cross-check (cool-ish runs):**

| Tool | Config | Prefill (tok/s) | Decode (tok/s) |
|---|---|---:|---:|
| `llama-bench` | GGUF q8_0 KV, pp512/tg128 | 292.8 ± 72 | 23.65 ± 0.56 |
| `llama-bench` | GGUF q4_0 KV, pp512/tg128 | 212.6 ± 3 | 23.12 ± 0.75 |
| MLX `benchmark.py` | CTX-64K, 512/128 | 187.8 | 27.8 |
| MLX `benchmark.py` | CTX-128K, 512/128 | 189.3 | 28.0 |
| MLX `benchmark.py` | CTX-256K, 512/128 | 146.7 | 21.7 |

Context size barely changes short-prompt speed on either engine — it changes
how much KV can be retained, not how fast a short answer is produced.

**KV choice at 256K:** q8_0 KV *does* load and generate at 262,144 (answer `391`),
but RSS was ~7,533 MB versus ~5,322 MB for q4_0, with no measured quality gain.
q4_0 therefore remains the 256K default.

---

## 5. Final recommended configuration (applied)

### GGUF / llama.cpp
- **64K → `q8_0` KV** (new script `run_spark_x26_4b_64k_q8.sh`). Lowest memory
  (~3.9 GB) and best measured decode of the GGUF set; quality identical.
- **128K → `q8_0` KV** (unchanged). ~5.1 GB, 10/10, 4/4.
- **256K → `q4_0` KV**: benchmarked but **removed from the `master.sh` menu**
  on 2026-12-03. It was dominated by 128K-Q8 (more memory 5.32 vs 5.24 GB,
  lower-fidelity q4_0 KV, slower decode, identical quality). The launcher
  `scripts/run_spark_x26_4b_256k.sh` remains on disk for manual use/restore.
- Kept: t=4, b2048/ub512, ngl99, flash-attn, mmap+mlock, temp1/top-p.95/top-k20,
  reasoning auto/high.

### MLX / Spark-MLX-LLM
- All three CTX scripts now launch with `--thinking --reasoning-effort high`
  (model-template default) because that is what fixes reasoning 2/4 → 4/4.
- `THINKING=0` env override restores `--no-thinking` for latency-sensitive use.
- Kept: temp0, top-p1, top-k0, min-p0, prefill-step-size 512, prompt-cache-size 1,
  model-precision KV, `--max-tokens 4096`, 127.0.0.1:8080.
- `spark-mlx-ext` remains unbuilt (no Xcode `metal`); native-MLX fallback is
  what was benchmarked. No `kv8` / `w8a8` claim.

### `master.sh`
- Registered the new 64K GGUF profile (menu index shifts by one).
- Registry notes updated with measured facts/reasoning/stability, temp, memory,
  and a pointer to this document.
- No changes to `model.default`, `model.base_url`, `model.provider`, `server`,
  `DEFAULT_REMOTE_URL`, or `http://<HOST>:8080/v1`.

---

## 6. Truncation fix (`finish_reason='length'`)

Hermes reported `Response truncated (finish_reason='length') - model hit max output
tokens`. `agent/turn_truncation.py` emits that exact string only when the prompt
did *not* fill the context window — so it is an **output-cap** problem, not a CTX
problem. A Hermes request dump showed `reasoning_effort: high` but **no**
`max_tokens` field, so the server's `--max-tokens` is the binding cap.

Reproduction on the 4096-cap server (before the fix): the prompt *"Count from 1 to
300, one number per line"* with thinking high consumed **4,560 completion tokens**
before finishing — guaranteed truncation at 4096. After raising the cap to 16,384,
the same request returned `finish_reason=stop` with 4,560 tokens at 2.83 GB RSS.

Applied:
- MLX scripts: `MAX_TOKENS` default **4096 → 16384** (thinking high can consume
  thousands of tokens before the answer).
- GGUF scripts: `MAX_TOKENS` default **4096 → 8192** (`--reasoning-budget 2048`
  plus answer).
- Both remain overridable via `MAX_TOKENS=...`.

`REASONING_EFFORT=low` was A/B tested on the 4 reasoning questions: 4/4 correct
at both `low` and `high`, with similar token use on easy prompts (47–138 tokens).
It is available as an env override for latency-sensitive sessions, but Hermes
sends its own `reasoning_effort: high` per request, so server-side changes to the
effort may be overridden — the cap increase is the reliable fix.
**Restart the server via `master.sh` for the new cap to take effect.**

## 7. Bottom line

- **Factuality and stability are identical across all six profiles** (10/10,
  3/3). The only real quality difference is MLX reasoning: thinking ON is
  required (4/4 vs 2/4), and it is now the default.
- **Memory:** MLX is the clear winner (~2.8 GB flat across CTX); GGUF scales
  3.9 → 5.1 → 5.3 GB (q4_0 at 256K).
- **Speed:** broadly comparable — GGUF and MLX both land ~20–28 tok/s decode on
  this fanless M4; GGUF has faster prefill (~210–293 vs ~147–209 tok/s), MLX has
  slightly steadier decode in the later runs. No 3× claim is supported.
- **CTX choice:** use 64K unless prompts actually exceed it; it is the
  lowest-memory profile on both engines with no measured quality/speed penalty.
- Hermes `tps` is not included here: it folds in prefill, tool schemas and agent
  overhead. It was deliberately out of scope for this benchmark.

---

## 8. Open issue — MLX repetition at long generation (2026-12-04)

The matrix above used short generations (~1K tokens) and did not reproduce the
long-form repetition seen in agent sessions. A later investigation session was
cut short by exhausted API credits before it could write the follow-up sweep.
This section is the handoff and now carries the sweep results.

### Suspected causes (not yet confirmed)

- MLX launchers default to **greedy** (`TEMP=0.0`, `TOP_P=1.0`, `TOP_K=0`,
  `MIN_P=0.0`, no penalties). Spark's model card and
  `generation_config.json` recommend `temperature=1.0`, `top_p=0.95`; the GGUF
  launchers use `temp=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.05`.
- `Spark-MLX-LLM/spark_mlx_llm/model.py` has an **uncommitted** patch that
  forces `RotatingKVCache(max_size=max_position_embeddings)` on full-attention
  layers too. That changes full-attention retention and quantization behavior;
  the original code used `KVCache()` for those layers.
- `mlx_lm` batch-rotating-cache indexing/offset behavior during chunked prefill
  beyond the 512-token sliding window, and prompt-cache trimming/eviction.
- `PROMPT_CACHE_SIZE=1` can evict the system segment between turns; the 256K
  profile's 2 GiB prompt cache is aggressive for 16 GB unified memory.
- fp16 weights vs the reference bf16 path, and 4-bit tied embeddings vs the
  GGUF's higher-bit embedding/output tensors.
- Unterminated thinking tags / dropped reasoning between turns can invalidate
  the prefix cache and corrupt multi-turn chat-template parsing.

### Diagnostic script

`benchmark_scripts/spark_mlx_diagnostic_sweep.sh` — implemented and verified
(`bash -n`, embedded Python compiles, mock client, sandbox runs); **run**.

It covers:

- sampling profiles: `greedy`, `spark` (model card), `gguf` (reference),
  `antiloop`, `antiloop2`
- thinking on/off (per request, plus server-level A/B)
- prefill `128 / 512 / 2048`
- prompt-cache size `0 / 1 / 4`
- context tiers `64K / 128K / 256K`
- current rotating-all-layers cache vs stock full-attention `KVCache`
  (monkey-patched wrapper, no source edits)
- workloads: count-to-200, 900-word non-repetitive guide, reasoning, factual,
  tool calls, multi-turn retention, needle at 8K/32K/64K, 3× stability
- server RSS/swap sampling, per-request TTFT/tok/s, finish reason, 12-gram
  repetition metrics, and a ranked `SUMMARY.md`

Run it with:

```bash
./benchmark_scripts/spark_mlx_diagnostic_sweep.sh --mode probe     # ~20-40m, 64K longform thinking on, all profiles
./benchmark_scripts/spark_mlx_diagnostic_sweep.sh --mode quick     # short tasks + longform on greedy/spark + think-off
./benchmark_scripts/spark_mlx_diagnostic_sweep.sh                # standard
./benchmark_scripts/spark_mlx_diagnostic_sweep.sh --mode full     # ~2-3 h
```

The `--mode quick` run completed first (results: `spark_mlx_sweep_20261204_133540`):
thinking-on longform never emitted content (8K budget fully consumed). The
`--mode probe --max-output 32768` follow-up (`.../160838`) confirmed the thinking
channel never terminates within ~32K tokens for any sampling profile — repetition
in the reasoning channel keeps growing (greedy repeat 9 → 14) — while thinking-off
longform already completed cleanly (repeat = 1).

Results land in `benchmark_scripts/results/spark_mlx_sweep_<timestamp>/`.
The script does not change launcher defaults or model source. Do not promote a
sampling profile until its `SUMMARY.md` shows both high correctness and low
repetition; speed alone is not a quality signal.

Not covered by this script: KV-cache quantization (`--kv-bits`) and dtype
switching, because the current `spark-mlx-server` CLI does not expose them.
Those would need a separate monkey-patch experiment.

## 2026-12-04 final finding — thinking-on long generation is broken

- `--mode quick` (real): thinking-on longform burned the 8K budget with zero
  content for every profile; thinking-off completed cleanly.
- `--mode probe --max-output 32768` (real): thinking channel never terminated
  within 32K tokens for any profile; reasoning 12-gram repetition grew with
  budget (greedy repeat 9 → 14).
- `--mode quick --tests longform --profiles greedy,spark,gguf,antiloop` (real,
  `.../184927`): thinking-off longform clean for all four profiles (ok 100%,
  repeat 1, content 670–949 words, ~29 tok/s).

Applied fix (smallest evidence-backed change): MLX launchers
(`scripts/run_spark_x26_4b_mlx_ctx64k.sh`, `scripts/run_spark_x26_4b_mlx_ctx256k.sh`)
now auto-set `THINKING=0` when `MAX_TOKENS > 4096`.

Remaining: fresh agent session with updated launcher for final no-loop
verification; stock-cache A/B via `--mode full`.
