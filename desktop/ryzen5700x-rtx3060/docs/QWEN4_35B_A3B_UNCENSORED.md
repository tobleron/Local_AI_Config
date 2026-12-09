# Qwen4-35B-A3B-Uncensored — best parameters for THIS hardware

**Model:** `models/Qwen4-35B-A3B-OpenUncensored/OpenUncensored_Qwen4-35B-A3B-Uncensored-Q4_K_L.gguf`
(39.0 GB, bartowski imatrix **Q4_K_L**) + vision projector
`mmproj-OpenUncensored_Qwen4-35B-A3B-Uncensored-bf16.gguf` (0.9 GB bf16)
Source: https://huggingface.co/bartowski/OpenUncensored_Qwen4-35B-A3B-Uncensored-GGUF
Architecture `qwen4exp`, 35B total / ~3B active, 256 MoE experts (8+1)/token, hybrid
recurrent+attention, native context 1,048,576. Uncensored. Apache-2.0.

**Priority order applied: 1. Factuality 2. Stability 3. Speed.**
**MTP OFF** (`--spec-type none`). **Vision ON** (mmproj + offload).
**Engine: llama.cpp b12969+** (see §Engine).

**Hardware measured on:** NVIDIA **RTX 3060 12 GB**, AMD **Ryzen 7 5700X** (8c/16t),
**62 GB RAM**, CUDA 13.4. (`docs/MODELS.md` machine.)

**Launch:** `bash scripts/run_qwen4-35b-a3b_openuncensored.sh`
**Orchestrator:** entry `Qwen4-35B-A3B-Uncensored (256K + vision)` (key 31)
**Per-model folder:** `docs/models/Qwen4-35B-A3B-Uncensored/`
**Raw data:** `logs/qwen4_sweep_20261206_045258/` (summary.md + per-window JSON)
**Reproduce sweep:** `bash scripts/benchmark_qwen4_context.sh` (64K→256K, every 16K)

---

## 1. What was measured (and in what order)

The sweep (`scripts/benchmark_qwen4_context.sh` + `scripts/qwen4_probe.py`) starts a
fresh server per context window and measures, in priority order:

1. **FACTUALITY** — `docs/benchmarking-tools/factcheck_qwen38.py`: 24 known-answer
   questions, **temperature 0 AND at operational temp**; harness = deterministic
   recall; artifacts checked by hand.
2. **STABILITY** — `scripts/test_llm_profile.py --quick` (repetition-loop +
   tool-call-loop + multi-turn memory), no fixed seed; **plus needle retrieval**
   (~ctx-2500-token doc, embedded `ZEPHYR-4417-ALPHA`, ~50% depth, verbatim quote;
   fill also measures full-window prompt speed).
3. **SPEED** — server `timings`: prompt-processing tok/s, generation tok/s, wall
   time, VRAM (nvidia-smi). **Speed is last.**

Plus, once at 128K: `docs/benchmarking-tools/repsweep_qwen38.py` (7 sampling configs
× 8 loop-prone prompts, `test_llm_profile.analyse`/`is_loop`) for sampling choice;
a **reasoning ON vs OFF** comparison; an **operational-temperature** comparison
(temp 0.0 / 0.6 / 1.0); and a **thread-count** check. Sampling tuning on this
hybrid family follows `docs/QWOPUS36_GENERALIST_PROFILE.md`,
`docs/QWEN38_27B_256K_BENCHMARKS.md`, `docs/MODEL_FACTUALITY_RISK_RANKING.md`.

---

## 2. FINAL CHOSEN DEFAULTS (best on this hardware)

```text
# factuality > stability > speed ; MTP OFF ; VISION ON ; no fixed seed
model            : OpenUncensored_Qwen4-35B-A3B-Uncensored-Q4_K_L.gguf   (Q4_K_L imatrix)
mmproj (vision)  : mmproj-OpenUncensored_Qwen4-35B-A3B-Uncensored-bf16.gguf  --mmproj-offload
engine           : llama.cpp b12969+  (engines/llama.cpp-qwen4 @ b12969)  NOT b12109
ctx              : -c 262144            # 256K; every window 64K->256K verified; 128K ~+0.7 tok/s
kv cache         : -ctk q8_0 -ctv q8_0  # near-lossless; tiny hybrid KV; fits 12GB (q4_0/f16 optional)
flash attn       : -fa on
parallel         : -np 1
memory fit       : -fit on -fitt 1024   # auto GPU/CPU split; NOT with -ngl; -lm mmap; CPU-MoE auto
mmap             : -lm mmap             # 62GB RAM; no pinned 39GB alloc
threads          : -t 8 -tb 16           # gen vs batch threads (8c/16t); verified
batch            : -b 1024 -ub 512      # ub 512 safe at 256K on 12GB (ub 4096 OOMs, local docs)
cache            : no --cache-reuse     # hybrid SSM can't reuse prefixes; no-op
stability        : --no-context-shift    # no forgetting/truncation; --timeout 1800; --n-predict 16384
MTP/speculative  : --spec-type none      # OFF (see §4); nothing --spec-draft-*
reasoning        : --reasoning off       # measured better (§5); on+budget 4096 available
template         : --jinja --chat-template-file models/chat_template_qwen4.jinja  (embedded == mirror)
sampling         : --temp 0.6 --top-p 0.95 --top-k 20 --min-p 0.05
                   --presence-penalty 1.0 --repeat-penalty 1.0 --repeat-last-n 64
                   --frequency-penalty 0.0   # no seed
server           : --host 127.0.0.1 --port 8080 --alias Qwen4-35B-A3B-Uncensored
```

**Full launch line:** `docs/models/Qwen4-35B-A3B-Uncensored/recommended-settings.md`.
**Env-overridable** in `scripts/run_qwen4-35b-a3b_openuncensored.sh` (CTX_SIZE, TEMP,
REASONING, KV_CACHE_TYPE, THREADS, BATCH_SIZE, LLAMA_BIN, MMPROJ_ENABLED, SPEC_TYPE, …).

### Why each choice (factuality > stability > speed + local docs + card)

| Choice | Reason |
|---|---|
| **Q4_K_L** | bartowski recommends Q4_K_L/Q4_K_M; imatrix + per-tensor layout keep sensitive weights higher; factuality-first → biggest K-quant that fits RAM. |
| **q8_0 KV** | near-lossless; KV tiny on `qwen4exp` (11 full-attn × 2 kv-heads × 256, QSA ×4); fits 256K in ~11 GB; f16 if VRAM allows, q4_0 for margin. |
| **256K ctx** | no factuality/stability loss measured; fits 12 GB; native 1M available; 128K ~+0.7 tok/s. |
| **MTP OFF** | user requirement; `qwen4exp.nextn_predict_layers=1` present but unused; local measured net loss + KV overhead (`docs/QWEN38…`, `HERMES_QWOPUS…` §8). |
| **vision ON** | user requirement; bf16 mmproj + GPU offload; verified live; never disabled. |
| **reasoning off** | measured 24/24 vs 21/24 + no think-loop + ~15% faster (§5); `on`+4096 available. |
| **temp 0.6** | measured 24/24 + no loops; cold-lean for factuality; avoids hybrid cold-temp looping (temp≥0.6; local Qwen3.5/3.6); **card temp=1.0 also 24/24+no-loops** (§5); factual scoring itself uses temp=0. |
| **top_k 20 / top_p 0.95** | model card + embedded GGUF + upstream `generation_config.json`. |
| **min_p 0.05** | local finding: `min_p=0.0` disables sampler → repetition trigger. |
| **presence 1.0 / repeat 1.0 / last_n 64 / freq 0** | local anti-loop for Qwen3.5/3.6-hybrid + Qwen3.8; `repeat 1.05` & `presence 1.5` hurt; `freq` stacking hurts; no fixed seed. |
| **no-context-shift** | `docs/LLAMA_CPP_FIXES.md`; prevents forgetting/truncation; with `-np 1`. |
| **-fit on / -lm mmap / CPU-MoE** | 39 GB model on 12 GB card; only 8+1 experts read/token; no `-ngl` with `--fit`; mmap; ~11 GB VRAM. |
| **-t 8 -tb 16** | 8c/16t; SMT for prompt; gen not hurt by 16 (measured); `-ub 512`. |

---

## 3. CONTEXT-WINDOW SWEEP — every window 64K → 256K (16K steps, 13 windows)

Same fixed params (§2) per window; only `-c` changes. **Factuality and stability
hold at EVERY window.** Speed declines gently; VRAM flat.

| ctx | facts@temp0 | facts@op | stable | needle | prompt tok/s | gen tok/s | full-window fill tok/s | VRAM MiB | total s |
|----:|:--:|:--:|:--:|:--:|--:|--:|--:|--:|--:|
| 64K | 24/24 | 24/24 | PASS | ok | 83.8 | 38.08 | 428.9 | 10882 | 319.0 |
| 80K | 24/24 | 24/24 | PASS | ok | 82.9 | 37.84 | 424.0 | 10800 | 338.2 |
| 96K | 24/24 | 23/24* | PASS | ok | 82.0 | 37.39 | 421.0 | 10936 | 390.4 |
| 112K | 24/24 | 24/24 | PASS | ok | 80.4 | 37.24 | 412.9 | 10794 | 430.9 |
| 128K | 24/24 | 24/24 | PASS | ok | 80.1 | 37.02 | 407.3 | 10922 | 470.0 |
| 144K | 24/24 | 23/24* | PASS | ok | 78.4 | 36.96 | 400.0 | 10780 | 523.2 |
| 160K | 24/24 | 24/24 | PASS | ok | 77.3 | 36.62 | 395.2 | 10908 | 571.8 |
| 176K | 24/24 | 24/24 | PASS | ok | 77.5 | 36.37 | 390.2 | 10972 | 612.6 |
| 192K | 24/24 | 24/24 | PASS | ok | 76.0 | 35.93 | 383.9 | 10894 | 675.9 |
| 208K | 24/24 | 24/24 | PASS | ok | 75.6 | 35.76 | 379.9 | 10958 | 714.2 |
| 224K | 24/24 | 24/24 | PASS | ok | 74.6 | 35.47 | 373.5 | 10880 | 773.4 |
| 240K | 24/24 | 24/24 | PASS | ok | 73.7 | 35.10 | 370.8 | 10944 | 783.2 |
| 256K | 24/24 | 24/24 | PASS | ok | 72.1 | 34.81 | 365.5 | 10866 | 805.4 |

\* `facts@op` 23/24 at 96K/144K = **known harness artifact**, not a model error:
question `Is the square root of 2 equal to 1.41421?`, expected `approximation`;
model answers `No — not exactly… √2 ≈ 1.41421356… irrational`, which is
**factually correct** but doesn't contain the word `approximation`. Same question
scores at temp-0 (`facts@t0`=24/24). See `docs/MODEL_FACTUALITY_RISK_RANKING.md`
note on `*` harness artifacts. Raw per-window output in `logs/qwen4_sweep_20261206_045258/`.

**Reading the table (speed last):** factuality 24/24 & stability PASS & needle ok
everywhere; prompt tok/s ~84→72 and gen tok/s ~38.1→34.8 slowly fall with `-c`;
full-window prompt-ingestion ~429→365 tok/s; **VRAM ~10.8–11.0 GB of 12 GB at ALL
windows including 256K — no OOM, no `--n-cpu-moe` tuning needed.**

**Recommendation:** default **256K (262144)** for no factuality/stability cost;
drop to **128K (131072)** if you want ~+0.7 tok/s and don't need the window.
**Minimum solid pick is 64K** with identical factuality + stability + top speed.
"All context windows" were verified at **16K granularity**; any `-c` between these
works (hybrid KV is tiny); re-run `STEP_K=4 bash scripts/benchmark_qwen4_context.sh`
for finer granularity. Native model max is 1,048,576; not benchmarked above 256K
(per task scope), no YaRN needed at ≤256K.

---

## 4. MTP — OFF (explicit)

- GGUF has `qwen4exp.nextn_predict_layers = 1`; bartowski says MTP layers included
  at Q4_0 and `--spec-type draft-mtp` enables speculative decoding.
- **We ship `--spec-type none`.** No `--spec-draft-*`. **MTP OFF** (user
  requirement; on this hardware MTP/speculative is a net loss + extra KV/RAM;
  local findings `docs/QWEN38_27B_256K_BENCHMARKS.md`, `docs/HERMES_QWOPUS…` §8;
  Qwopus-MTP source folder exists but MTP entries aren't used).
- `SPEC_TYPE=draft-mtp` can re-enable if you accept the trade-off; not default.

---

## 5. Factuality & stability evidence (temperature / reasoning / sampling)

- **Factuality harness:** 24/24 deterministic known-answer; **temp 0 / 0.6 / 1.0
  ALL 24/24** on Qwen4 here; needle retrieval ok at every ctx; no measured
  hallucination on arithmetic/geography/symbol items. (Small harness; not a broad
  benchmark — `docs/MODEL_FACTUALITY_RISK_RANKING.md`.)
- **Stability harness:** `test_llm_profile.py --quick` **PASS no repetition** at
  every ctx; plus full `--quick` PASS; `repsweep_qwen38.py` (7 sampling sets × 8
  loop-prone prompts): no *real* loops; only literal-repeat prompt `quotes`
  (`repeat "banana" 20 times`) self-triggers `worst_window=2` which is correct
  output (loop threshold in `is_loop` is 4).
- **Repetition causes avoided** (local docs on Qwen3.5/3.6-hybrid + Qwen3.8):
  `min_p=0.0`, `presence=0`, `temp<0.6`, `top_p<0.8`, `repeat_penalty=1.05`,
  `frequency`+`presence` stacking, fixed seed replay, thinking-mode think-loops
  (budget), empty/stub tool results, `-ub 4096` OOM. `--no-context-shift`.
- **Reasoning ON vs OFF (128K, same params):** OFF = 24/24 + 24/24 + PASS + needle
  + ~37 t/s + ~477s total; **ON = 23/24 + 21/24 + PASS + needle + ~37 t/s + ~656s**.
  → **reasoning OFF** for factuality+stability+speed. If you enable thinking:
  `REASONING=on`, `--reasoning-budget 4096`, `temp 0.95`, `top_p 0.95`, `top_k 20`,
  `min_p 0.05`, `presence 1.25`, `repeat 1.0`, `reasoning_format auto`, leave
  content/`reasoning_content` separated; watch think-loops (local finding #1).
- **Operational temp:** model card temp=1.0 (=embedded=upstream) **and** temp=0.6
  both 24/24 + no loops on Qwen4; we ship **0.6** (cold-lean factuality +
  hybrid anti-loop); factual scoring uses temp=0; `TEMP=1.0` env matches card.
- **No fixed seed** (local: fixed seeds replay failures); `SEED=` only for A/B.

---

## 6. ENGINE — llama.cpp needs update (b12969+); NOT satisfied by current b12109

**Verified.** Qwen4 uses new architecture `qwen4exp` + pre-tokenizer `qwen4`.

- Model page: quants built with **llama.cpp b12969**; "if this model's
  architecture is newly supported, you'll need that release or newer."
- **Current repo engine `engines/llama.cpp` = b12109 (commit 13ec8f614) FAILS:**
  `error loading model vocabulary: unknown pre-tokenizer type: 'qwen4'`
  (its source has `LLM_ARCH_QWEN4EXP` but not `tokenizer_pre=="qwen4"`).
- **Fix:** built a separate engine `engines/llama.cpp-qwen4` as a git **worktree
  @ tag b12969** (commit `74e7f4465`, `model: qwen4 (#33626)`), CUDA sm_86,
  `cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DLLAMA_CURL=OFF`,
  `--version` = `1.1.0-dev (build 12969, commit 74e7f4465)`. Left existing
  `engines/llama.cpp` (b12109) and `llama.cpp-bonsai`/`llama.cpp-prism` untouched.
- **This model's script uses `engines/llama.cpp-qwen4`**; `LLAMA_BIN` overrides.
  Other models keep the b12109 engine. To update the main engine for everything,
  rebuild `engines/llama.cpp` at b12969+ (fetch + `cmake --build`) — but test
  other models; not done here to avoid disturbing working profiles.
- Qwen4-related upstream commits seen: `#33626 model: qwen4`, `#29761 Qwen4Exp:
  add MTP`, `#27941 qwen4exp: fix … mtmd input, cuda abort`, `#28123 qwen4exp:
  recurrent state rollback`, `#28569 re-enable -sm tensor`. Latest upstream tag
  at fetch time ~b13023; **b12969 is sufficient**.
- Vision uses `libmtmd`; mmproj loaded; `--mmproj-offload`. Works on b12969.

---

## 7. VISION — mmproj, never disabled

- `--mmproj …-bf16.gguf --mmproj-offload`; GPU projector; `MMPROJ_ENABLED=0` only
  to disable. bf16 mmproj (f16 variant upstream; bf16 local artifact).
- Embedded image token id 248056; Qwen4 template handles media ordering;
  `--jinja`. Send OpenAI `image_url` content parts. **Verified**: red square +
  text image correctly described on llama.cpp b12969.
- mmproj adds ~0.9 GB; on GPU reserves ~ small VRAM; VRAM still ~11 GB at 256K.

---

## 8. Local docs + online used to derive this (not skipped)

- **Local:** `docs/MODELS.md`, `docs/LLAMA_CPP_FIXES.md`, `docs/MAXIMUM_CONTEXT_GUIDE.md`,
  `docs/MODEL_FACTUALITY_RISK_RANKING.md`, `docs/QWEN36_35B_UD_Q6_XL_OPTIMIZATION.md`,
  `docs/QWEN38_27B_256K_BENCHMARKS.md`, `docs/QWEN38_27B_BENCHMARK_FINDINGS.md`,
  `docs/QWEN38_27B_NEOCODER_MAX_128K.md`, `docs/QWOPUS36_GENERALIST_PROFILE.md`,
  `docs/HERMES_QWOPUS_STABILITY_OPTIMIZATION.md`, `docs/QWOPUS_256K_HALLUCINATION_ASSESSMENT.md`,
  `docs/HERMES36_QWEN_MULTIMODAL_RECONFIG.md`, `docs/HERMES36_GENESIS_CONFIG_GUIDE.md`,
  `docs/ORCHESTRATOR_GUIDE.md`, `docs/benchmarking-tools/README.md`,
  `scripts/run_qwen3.6-35b_ud_q6xl*.sh`, `scripts/run_qwen3.8-27b_neocoder_*.sh`,
  `scripts/run_qwopus3.6-35b_a3b_*.sh`, `scripts/run_holo-3.1-4b_256k.sh`,
  `scripts/test_llm_profile.py`, `scripts/fetch_model_docs.py`.
- **Online:** model card + embedded GGUF + `layouts/` + `OpenUncensored_…calibration`
  + `OpenUncensored_…imatrix` + mmproj (bartowski repo); upstream `Qwen/Qwen4-35B-A3B`
  `generation_config.json`; llama.cpp repo + tag **b12969** + qwen4exp sources +
  `docs`/multimodal `libmtmd`; local-docs-on-low-resource-devices guidance. URLs +
  dates: `docs/models/Qwen4-35B-A3B-Uncensored/sources.md`.

## 9. Files added

- `scripts/run_qwen4-35b-a3b_openuncensored.sh` — launch script (env-overridable)
- `orchestrator.sh` — menu entry **31** `Qwen4-35B-A3B-Uncensored (256K + vision)`; `MODEL_COUNT=31`
- `scripts/benchmark_qwen4_context.sh` — 64K→256K sweep driver
- `scripts/qwen4_probe.py` — per-window factuality+stability+speed+needle probe
- `docs/models/Qwen4-35B-A3B-Uncensored/` — `README.md`, `recommended-settings.md`,
  `sources.md`, `chat_template.jinja`, `mmproj-….info.md`, `system-prompts/`
- `models/chat_template_qwen4.jinja` — mirrored Qwen4 template
- `engines/llama.cpp-qwen4/` — llama.cpp **b12969** CUDA build (worktree; git-ignored artifacts)
- `docs/QWEN4_35B_A3B_UNCENSORED.md` — this file
- raw sweep: `logs/qwen4_sweep_20261206_045258/`
