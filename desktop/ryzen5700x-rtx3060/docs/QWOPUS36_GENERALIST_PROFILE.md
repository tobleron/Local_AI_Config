# Qwopus3.6-35B-A3B — Generalist profile (tested, agent-ready)

**Status:** tested 2026-11-13 on this machine, with the 256K variant verified
with Hermes Agent on 2026-11-18. Two orchestrator entries per model at 128K,
four in total, plus the 256K Maxi entry 22. This file is the canonical record of
*how* the generalist profile was derived and *what was measured*, so the
reasoning survives when the Hugging Face pages change.

| | |
|---|---|
| **Family** | Qwopus3.6-35B-A3B Uncensored-Genesis, Hermes APEX (Mini + Maxi) |
| **Upstream card** | <https://huggingface.co/LuffyTheFox/Qwopus3.6-35B-A3B-Coder-Uncensored-Genesis-MTP-GGUF> |
| **Purpose** | Stable general chat + tool use for an OpenAI-compatible agent (Hermes agent), 128K or 256K context, on a 12 GB card |
| **Scripts** | `scripts/run_qwopus3.6-35b_a3b_{mini,maxi}_128k_generalist.sh`, `scripts/run_qwopus3.6-35b_a3b_maxi_256k_creative.sh` |
| **Orchestrator entries** | 18 (Maxi), 19 (Mini), 20/21 (the `THINKING=1` variants), **22 (Maxi 256K, Hermes-tested)** |
| **Machine** | RTX 3060 12 GB, Ryzen 7 5700X (8c/16t), 62 GB RAM, llama.cpp `b12109` (0.8.0-dev, `13ec8f614`) |

> The per-model folders
> ([Mini](models/Qwopus3.6-35B-A3B-Uncensored-Genesis-Hermes-APEX-Mini/),
> [Maxi](models/Qwopus3.6-35B-A3B-Uncensored-Genesis-Hermes-APEX-Maxi/))
> hold the card, template and system-prompt provenance. **This** file holds the
> generalist profile, its test evidence and the lessons.

---

## 1. Quick reference

```bash
# non-thinking generalist (default, recommended for agents)
./orchestrator.sh      # -> 19 (Mini, faster) or 18 (Maxi, stronger)

# same script, thinking enabled (hard 4096-token reasoning budget)
./orchestrator.sh      # -> 21 (Mini) or 20 (Maxi)

# Maxi at the full 256K window, tested with Hermes Agent (see §2c)
./orchestrator.sh      # -> 22

# outside the menu
THINKING=1 PORT=8080 bash scripts/run_qwopus3.6-35b_a3b_mini_128k_generalist.sh
```

At 128K the script switches behaviour on one variable, `THINKING` (0 =
non-thinking, 1 = thinking); everything else — context, offload, MoE cache, KV
type — is identical between the two. Entry 22 is the 256K exception: it pins a
different memory recipe (§2c) while keeping the non-thinking sampling of §2.

---

## 2. The final parameters

### Server / performance block (128K entries)

```
-c 131072        -t 8          -tb 16
-b 4096          -ub 2048
-ctk f16         -ctv f16      -ngl all
--n-cpu-moe 40   --moe-cache-mib 6144 (Mini) / 5632 (Maxi)
-lm none         --cache-ram 2048   --no-context-shift
-fa on           -np 1         --timeout 1800    --n-predict 16384
```

### Sampling block

| Flag | Non-thinking (default) | Thinking (`THINKING=1`) |
|---|---|---|
| `--temp` | 0.7 | 0.95 |
| `--top-p` | 0.80 | 0.95 |
| `--top-k` | 20 | 20 |
| `--min-p` | **0.05** | **0.05** |
| `--repeat-penalty` | 1.0 | 1.0 |
| `--repeat-last-n` | 64 | 64 |
| `--presence-penalty` | **1.0** | **1.25** |
| `--frequency-penalty` | 0.0 | 0.0 |
| `--seed` | *unset (random)* | *unset (random)* |
| `--reasoning` | off | on |
| `--reasoning-budget` | — | 4096 |
| `--reasoning-budget-message` | — | `OK, I've thought long enough. Let's answer.` |
| `--reasoning-format` | deepseek | deepseek |

### Template

```
--jinja --chat-template-file ${HOME}/AI/models/chat_template_qwen36_v21.4.jinja
```

The **clean** v21.4 template — no personality injection. Hermes sends its own
system message, so an injected persona is dead weight; a client system message
always wins over the injection anyway (see the model folder README).

---

## 2b. The profile family (one engine, several profiles)

Since 2026-11-13 the Qwopus family no longer carries four independent copies
of the launch line. `run_qwopus3.6-35b_a3b_{mini,maxi}_128k_generalist.sh` is
the **engine**; every other script is a thin wrapper that exports a handful of
environment variables and then execs the engine.

| Entry | Script | What it adds to the engine |
|---|---|---|
| 11 | `run_qwopus3.6-35b_a3b_maxi_128k.sh` | alias `…-Legacy` |
| 13 | `run_qwopus3.6-35b_a3b_mini_128k.sh` | alias `…-Legacy` |
| 15 | `run_qwopus3.6-35b_a3b_mini_128k_coder.sh` | coder persona template, thinking on, temp 0.6 |
| 16 | `run_qwopus3.6-35b_a3b_maxi_128k_creative.sh` | creative persona template, thinking off |
| 17 | `run_qwopus3.6-35b_a3b_maxi_128k_coder.sh` | coder persona template, thinking on, temp 0.6 |
| 18–21 | `run_qwopus3.6-35b_a3b_{mini,maxi}_128k_generalist.sh` | nothing — this *is* the engine |
| 22 | `run_qwopus3.6-35b_a3b_maxi_256k_creative.sh` | 256K memory recipe (`-c 262144`, `--n-cpu-moe 33`, no MoE cache, `-b 1024 -ub 512`, `-lm mmap`), creative template, thinking off |

**Why.** The family had drifted: four copies of the launch line carried four
different sets of sampling values, and the copies that carried the card's
`presence_penalty=disabled / min_p=0.0 / seed=42` preset are the ones that
produced the repetition problems. One engine means one set of numbers to
tune, and no silent drift between profiles.

The persona profiles keep what makes them distinct — the injected
`System_Prompt_Coding.txt` / `System_Prompt_Creative.txt` and the thinking
mode — and drop the sampling that failed. The persona is only injected when
the client sends no system message, so for Hermes (which sends its own) the
creative and coder entries behave exactly like the generalist.

Nothing was removed: every script, every menu entry and every number keeps
its place. Only the duplication went away.

### The low-VRAM operating point

`MOE_CACHE_MIB=0 LOAD_MODE=mmap` switches the engine to the card-literal
layout — all routed experts on the CPU, no hot-expert cache:

| Mini configuration | VRAM | tg tok/s |
|---|---:|---:|
| `--n-cpu-moe 40 --moe-cache-mib 6144 -lm none` (default) | 11230 MiB | 60.35 |
| `--n-cpu-moe 40 -lm mmap` (no expert cache) | 5050 MiB | 42.72 |

Useful on an 8 GB card, or when a second model has to share the GPU. It works
through every profile:

```bash
MOE_CACHE_MIB=0 LOAD_MODE=mmap bash scripts/run_qwopus3.6-35b_a3b_mini_128k.sh
```

---

## 2c. The 256K variant (entry 22, Hermes-tested)

The 128K block above does not scale to 256K: the f16 KV cache alone grows to
~5120 MiB, which leaves no room for the 5632/6144 MiB expert cache, and
`--n-cpu-moe 40` with `-ub 2048` fails to allocate the prompt-processing
buffers. Entry 22 is a separate measured operating point, not a wider copy.

| Setting | 128K (18/20) | 256K (22) |
|---|---|---|
| `-c` | `131072` | **`262144`** |
| `--n-cpu-moe` | `40` | **`33`** — 7 of 40 MoE layers keep experts on the GPU |
| `--moe-cache-mib` | `5632` (Maxi) | **omitted** — no room for a hot-expert cache |
| `-b` / `-ub` | `4096` / `2048` | **`1024` / `512`** — `-ub 1024` OOMs at 256K |
| `-lm` | `none` | **`mmap`** — no 23.5 GiB pinned allocation |
| Sampling | §2 sampling block | unchanged |
| `--reasoning` | off / on | **off** |
| Measured VRAM | 11010 MiB (Maxi) | **11454–11488 MiB** |
| Measured generation | 10–50 tok/s | **~31–33 tok/s at 93K–113K context** |

Why `--n-cpu-moe 33`: `32` measured 11918 MiB and died with a CUDA OOM during
warmup, so `33` is the fastest safe value on a 12 GB card. If 256K is not
required, `CTX_SIZE=196608 MOE_CACHE_MIB=4608` is the 192K middle ground and
runs faster.

The launch script is `scripts/run_qwopus3.6-35b_a3b_maxi_256k_creative.sh`, a
wrapper around the generalist engine that pins the 256K memory variables. It
uses the creative template, but Hermes always sends its own system message, so
the persona is not injected and the sampling is exactly entry 18's.

For Hermes: set `model.context_length: 262144` (or leave it unset so Hermes
auto-detects `n_ctx` from `/v1/models`). A pinned `131072` caps the agent at
128K even though the server exposes 256K. Full details:
[`models/Qwopus3.6-35B-A3B-Uncensored-Genesis-Hermes-APEX-Maxi/HERMES_AGENT_256K.md`](models/Qwopus3.6-35B-A3B-Uncensored-Genesis-Hermes-APEX-Maxi/HERMES_AGENT_256K.md).

---

## 3. Why each sampling value (and what it deviates from)

| Value | Source of truth | Reasoning |
|---|---|---|
| `temp 0.7` / `top_p 0.80` / `top_k 20` | Qwen3.6-35B-A3B card, "Instruct (or non-thinking) mode"; Qwopus card, "Non Thinking mode → General" | The two cards agree exactly here. This is the upstream general profile. |
| `top_k 20` | also the GGUF's own `general.sampling.top_k` | The legacy scripts used 50 (inherited from the Hermes script) — not from any card. |
| `min_p 0.05` | **our deviation** | The cards say `min_p=0.0`, but in llama.cpp `0.0` *disables* the sampler, whose default is 0.05. Enabling it trims the low-information tail where loops live, at no measurable quality cost. |
| `presence_penalty 1.0` | Qwen card says 1.5 for non-thinking and general thinking; **we use 1.0** | llama.cpp subtracts the penalty from the logit of every already-generated token (`src/llama-sampler.cpp:2983`). At 1.5 it starts eating legitimate repeats — JSON keys, file paths, identifiers — and the card itself warns that high values cause language mixing. 1.0 still breaks loops. |
| `repeat_penalty 1.0` | Qwen card (always 1.0) and Qwopus card ("repeat_penalty disabled") | The old `1.05` came from `run_hermes3.6-35b_a3b_128k.sh` and appears in **no** upstream source. It divides the logits of the last 64 generated tokens — exactly where code identifiers and JSON keys live. |
| `frequency_penalty 0` | — | Never stack it on top of presence/repeat; combined penalties produce the "I don't know" collapse reported by users. |
| `seed` unset | cards say `seed=42` | A fixed seed makes every session replay the *same* output, including the same failure. Use `SEED=42` only for A/B comparisons. |
| non-thinking by default | — | The documented loop of this model family lives *inside* the think block, and thinking costs 300–4000 tokens before the answer. See §6. |

---

## 4. Research trail (sources, and what each one actually said)

| Source | Key statement |
|---|---|
| [Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) card | thinking general `temp 1.0 / top_p 0.95 / top_k 20 / presence 1.5 / repetition 1.0`; thinking coding `temp 0.6 … presence 0.0`; non-thinking `temp 0.7 / top_p 0.80 / presence 1.5`. "You can adjust the presence_penalty parameter between 0 and 2 to reduce endless repetitions." `generation_config.json` has **no** penalty keys at all. |
| [Qwen llama.cpp guide](https://qwen.readthedocs.io/en/latest/run_locally/llama.cpp.html) | "If you encounter repetition and endless generation, it is recommended to pass in addition `--presence-penalty` up to 2.0." |
| [QwenLM/Qwen3.8 issue #88](https://github.com/QwenLM/Qwen3.8/issues/88) | Official Qwen3.5-35B-A3B, unmodified, `temp 0.6 / top_p 0.95 / top_k 20 / repetition_penalty 1.0`: **17.4 %** of LiveCodeBench samples never emitted `</think>`; **84 %** of those were repetition loops *inside* the think block; 27.5 % truncation on hard problems. A Qwen team member replied: use `temp 1.0, presence_penalty 1.5, repetition_penalty 1.0`. |
| [HF discussion #20](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/discussions/20) | "My OpenClaw continue to repeat a same sentences and fail to work till context runs out" (LM Studio / OpenCode / Mac / even BF16). Fixes people converged on: `preserve_thinking: true`, `--reasoning-budget 4096` + `--reasoning-budget-message`, "you just need the correct chat template that's all". |
| [HF discussion #51](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/discussions/51) | Tool-use loops fixed by `preserve_thinking`; also a client-side `max_tokens` cap truncating the stream mid-tool-call was a cause of broken arguments. |
| [Qwopus card, pinned discussion #3](https://huggingface.co/LuffyTheFox/Qwopus3.6-35B-A3B-Coder-Uncensored-Genesis-MTP-GGUF/discussions/3) | The author states the fine-tune was built on a "broken" base model, that Genesis cannot repair vanished gradients, and that the result "is usable for uncensored coding, but **not usable for autonomous agentic workflows**". |
| [bswen Qwen3.5 guide](https://docs.bswen.com/blog/2026-03-24-qwen35-thinking-mode-parameters/) | "Presence penalty can discourage reuse, but a higher penalty can also damage useful repetition in code or structured output." Also notes the Qwen card is internally inconsistent (one section lists `presence_penalty=2.0`). |
| [CSDN 三参数调优指南](https://blog.csdn.net/weixin_30172941/article/details/162254393) | Single-author, unverified: `min_p 0.08 / repeat_penalty 1.15 / repeat_last_n 128 / temp 0.45` claimed to cut repetition 92 % → 3 %. Warns that `repeat_penalty > 1.4` and `min_p > 0.25` wreck output quality. Directionally consistent with the min-p reasoning above. |
| [timmoth llama.cpp guide](https://ai-learn.timmoth.com/lessons/llama-cpp-qwen3.6-35b-a3b-setup/) | Thinking general → `--temp 1.0 --top-p 0.95 --top-k 20 --presence-penalty 1.5`; instruct → `--temp 0.7 --top-p 0.8 --top-k 20`. |

---

## 5. What was tested, and how

### The harness

`scripts/test_llm_profile.py` is the reusable version of the ad-hoc scripts
used for this work. It runs against any OpenAI-compatible endpoint and checks
exactly the things that broke in this project:

```bash
# default (non-thinking) profile
python3 scripts/test_llm_profile.py --url http://127.0.0.1:8080

# thinking profile
python3 scripts/test_llm_profile.py --url http://127.0.0.1:8080 --think

# fast pass (skips the stress prompts and the 122K-token test)
python3 scripts/test_llm_profile.py --url http://127.0.0.1:8080 --quick

# reproduce a specific sampling profile
python3 scripts/test_llm_profile.py --url http://127.0.0.1:8080 \
    --temperature 0.6 --top-p 0.95 --top-k 20 --min-p 0.0 \
    --presence-penalty 0.0 --repeat-penalty 1.05
```

Exit code 0 means no repetition was detected. It covers: the core suite
(explain / code / long-form / tool call), multi-turn memory, the agentic tool
loop, eight loop-prone stress prompts, and a ~122K-token needle test.

Two things it deliberately does **not** do, because they produced false
positives during this work: it does not treat repeated markdown structure as a
loop (it prints the matched block for a human to judge), and it never feeds
stub tool results (that reliably provokes a tool loop that is not the model's
fault).

| Test | What it checks | Result (Mini) | Result (Maxi) |
|---|---|---|---|
| Server start | VRAM | **11216 MiB** of 12288 | **11010 MiB** of 12288 |
| Core suite (7 cases) | explain / code / long-form / tool call / 3-turn memory / follow-up | 7/7 clean, **0 repetition** | 7/7 clean, **0 repetition** |
| Tool call | OpenAI `tools` array | `get_weather({"city":"Athens","unit":"celsius"})`, `finish_reason=tool_calls` | same |
| Agentic loop | 4 tools, results fed back | 4 calls in **1 round**, then a correct summary | same |
| Long context | 121,909-token prompt + needle | needle recovered **verbatim** | same |
| Reasoning budget | `--reasoning-budget 256` | thinking cut at the budget, closing message injected, full answer still produced | — |
| Speed | generation | 46–70 tok/s | 10–50 tok/s |
| Prompt processing | at 122K context | ≈760 tok/s | ≈760 tok/s |

Sampling profiles cross-tested with 8 loop-prone prompts (self-verifying maths,
40-item enumeration, full class implementation, ambiguous advice, deep technical
explain, self-reflection, code-with-tests, long plan):

```
general      temp 0.7  top_p 0.80 top_k 20 min_p 0.05 presence 1.0 repeat 1.0   -> 0 loops
legacy       temp 0.7  top_p 0.90 top_k 50 min_p 0.00 presence 0.0 repeat 1.05  -> 0 loops
coder        temp 0.6  top_p 0.95 top_k 20 min_p 0.00 presence 0.0 repeat 1.0   -> 0 loops
general_think temp 0.95 top_p 0.95 top_k 20 min_p 0.05 presence 1.25 repeat 1.0  -> 0 loops
coder_think  temp 0.6  top_p 0.95 top_k 20 min_p 0.00 presence 0.0 repeat 1.0   -> 0 loops
```

**A hard repetition loop could not be reproduced in any profile, in either
thinking mode.** So this profile is *not* a proven fix for the user's original
symptom — it is a profile with the upstream-documented loop triggers removed
(min-p enabled, presence penalty on, non-thinking by default, reasoning budget
armed) that passed every functional test.

---

## 6. Findings and corrections (read this before changing the profile)

### 6.1 `--jinja` is ON by default in this llama.cpp build

`common/common.h:655` → `bool use_jinja = true;`, and it is only forced off for
`LLAMA_EXAMPLE_COMPLETION` and `LLAMA_EXAMPLE_MTMD`. The server therefore uses
the GGUF's embedded Jinja template **even without** `--jinja` on the command
line.

*Correction to an earlier assumption in this project:* the "legacy" profiles
were thought to be effectively non-thinking (no `<think>` opener). They are
not — the embedded template renders `assistant\n<think>\n` too. The real
differences between legacy and the new profiles are **sampling**, **template
version**, and the `--reasoning` toggle.

### 6.2 The empty think block is the "thinking off" format of this template family

Both the official Qwen3.6 template and the Qwopus-embedded one render
`assistant\n<think>\n\n</think>\n\n` when `enable_thinking=false`. That is by
design, not a bug (see HF discussion #62 for a related report).

### 6.3 Penalties never touch the prompt — only the tokens generated in this response

`llama_sampler_penalties_accept` is called only for sampled tokens
(`src/llama-sampler.cpp:2955`), so `presence_penalty` / `repeat_penalty` /
`frequency_penalty` act on the **generated** text only. Two consequences:

- A 128K prompt is never penalised → instruction following is unaffected.
- **Penalties reset between requests.** They cannot prevent *cross-turn*
  repetition (the model repeating the same tool call in the next turn) —
  only repetition inside one response.

### 6.4 The most likely cause of agentic repetition: empty tool results

This was reproduced:

- Tool results of `{"result":"ok"}` → the model emitted the **identical four
  tool calls for three consecutive rounds**, then answered.
- The same tools returning **real payloads** (weather JSON, file content, test
  summary) → 4 calls in **one round**, then a correct summary.

If an agent loop repeats a tool call, check what the tool actually returns
before touching the sampler.

### 6.5 The model hallucinates agent-harness text

During a free-form answer the model emitted a line that looks like Hermes
harness output:

```
There is no "bash" tool, so this ran as "shell". Call "shell" directly.
```

The model is a Hermes fine-tune, so it has learned agent transcripts. Expect
occasional harness-shaped text in free-form answers.

### 6.6 Thinking eats the token budget

With thinking on, a simple request spends 300–1800 reasoning tokens; a
"be extremely thorough" request produced 1800+ tokens of reasoning before the
answer. At 30–60 tok/s that is 30–60 s per turn.

**Set the client-side `max_tokens` to ≥ 8192** when thinking is enabled, or the
reply (and possibly a tool call) is truncated mid-stream.

### 6.7 Only one model fits the card

Starting a second llama-server while the first holds the GPU dies with:

```
E ggml_backend_cuda_buffer_type_alloc_buffer: allocating 2560.00 MiB on device 0: cudaMalloc failed: out of memory
E llama_init_from_model: failed to initialize the context: failed to allocate buffer for kv cache
```

Use the orchestrator (it frees port 8080 and the VRAM first), not the script
directly.

### 6.8 MTP speculation stays off

`--spec-type draft-mtp` works but measured 47.36 tok/s vs 60.35 tok/s, needs
its own KV cache (does not fit at 128K f16), and was slower than no
speculation at all. Draft acceptance 0.657, mean length 2.31 — not enough to
pay for the extra context.

---

## 7. Troubleshooting ladder (if repetition comes back)

1. **Where is the repeat?** Inside `reasoning_content` → you are on a thinking
   profile: lower `--reasoning-budget` or switch to the non-thinking entry.
2. **Do the tool results carry real data?** See §6.4 — this is the first thing
   to check in an agent loop.
3. `presence_penalty` 1.0 → 1.25 → 1.5 (upstream's general value).
4. `min_p` 0.05 → 0.08.
5. `temp` 0.7 → 0.8.
6. Last resort: `repeat_penalty 1.05` with `repeat_last_n 128`.
7. If it still loops in **non-thinking** mode → suspect the template: drop
   `--chat-template-file` (keep `--jinja`, which falls back to the GGUF's
   embedded template) and retest.
8. If it loops on **both** templates → it is the model. The author's own note
   says this build is not usable for autonomous agentic workflows; at that
   point switch model rather than keep tuning.

---

## 8. Hermes agent integration notes

- `max_tokens` ≥ 8192 (see §6.6).
- Thinking is a per-request switch regardless of the server default:
  `"chat_template_kwargs": {"enable_thinking": true}` or
  `"reasoning_effort": "none"`.
- `message.reasoning_content` is populated (deepseek format) when thinking is
  on. llama.cpp keeps `preserve_reasoning` enabled by default
  (`common/arg.cpp:949`), and the v21.4 template honours it
  (`_preserve_thinking`), so the reasoning trace survives in the history.
  The server log confirms:
  `chat template supports preserving reasoning, it is enabled by default`.
- `-np 1` = one slot: 128K on entries 18–21, 256K on entry 22. Hermes'
  parallel subagents serialise. Use `-np 2` and accept 64K per slot if you need
  parallelism at 128K; at 256K a second slot does not fit.
- The server has **no `--mmproj`** in the generalist profiles → text only.
  Vision needs `mmproj-Qwopus3.6-35B-A3B-Uncensored-Genesis-Hermes-F16.gguf`
  (899 MB) from the upstream repo.

---

## 9. Files to touch when tuning

| File | What to change |
|---|---|
| `scripts/run_qwopus3.6-35b_a3b_{mini,maxi}_128k_generalist.sh` | the 128K parameters, and the header comment that must stay in sync |
| `scripts/run_qwopus3.6-35b_a3b_maxi_256k_creative.sh` | the 256K memory recipe (context, `N_CPU_MOE`, batch sizes, load mode) |
| `orchestrator.sh` | `MODELS[]` entries 18–22 (6th field = menu group, 5th = env) and `MODEL_COUNT` |
| `docs/MODELS.md` | status table |
| `docs/models/<Mini|Maxi>/README.md` | the per-model section for the generalist entries |
| `docs/models/<Mini|Maxi>/recommended-settings.md` | the deviations list |

---

## Related

- [`MODELS.md`](MODELS.md) — documentation policy and the status table
- [`models/Qwopus3.6-35B-A3B-Uncensored-Genesis-Hermes-APEX-Maxi/HERMES_AGENT_256K.md`](models/Qwopus3.6-35B-A3B-Uncensored-Genesis-Hermes-APEX-Maxi/HERMES_AGENT_256K.md) — entry 22: exact 256K flags, Hermes config, verification
- [`models/Qwopus3.6-35B-A3B-Uncensored-Genesis-Hermes-APEX-Mini/`](models/Qwopus3.6-35B-A3B-Uncensored-Genesis-Hermes-APEX-Mini/) — Mini folder
- [`models/Qwopus3.6-35B-A3B-Uncensored-Genesis-Hermes-APEX-Maxi/`](models/Qwopus3.6-35B-A3B-Uncensored-Genesis-Hermes-APEX-Maxi/) — Maxi folder
- [`models/Qwopus3.6-35B-A3B-Uncensored-Genesis-MTP/`](models/Qwopus3.6-35B-A3B-Uncensored-Genesis-MTP/) — the author's card, verbatim
- [`HERMES36_GENESIS_CONFIG_GUIDE.md`](HERMES36_GENESIS_CONFIG_GUIDE.md) — the older deep dive into the `--jinja` / `--reasoning` mechanics
