# Model Documentation Policy

**Every model served by `orchestrator.sh` must have a documentation folder
under `docs/models/`.**

The purpose: when the machine is offline, or when the Hugging Face page has
been edited or deleted, we must still know exactly how the model is meant to
be run — which parameters the author recommends, which chat template to use,
which system prompts exist, and where each of those artifacts came from.

The folders are the single source of truth. If you change a launch parameter,
update the model's folder in the same commit.

---

## The procedure

For each model you intend to add to `orchestrator.sh`:

### 1. Read the model's Hugging Face page

Open the model's page and extract, verbatim where possible:

| What to capture | Where it usually lives |
|---|---|
| Recommended quant(s) | "Usage" / "Ready to use" section |
| Context window minimum | "Important:" bullets |
| Engine flags | "Recommended Settings for …" section |
| KV cache quantization | same section |
| MoE / layer offload settings | same section |
| Active expert count | same section |
| Chat template | link to a `.jinja` file, often in another repo of the same author |
| System prompts | `System_Prompt*.txt` files in the repo |
| Sampling presets | "Thinking mode" / "Non Thinking mode" tables |
| Vision projector | `mmproj-*.gguf` file name |
| Required `--jinja` | "Important:" bullets |

### 2. Create the model folder

```
docs/models/<Model-Name>/          # exact model name as shown on HF
├── README.md                      # the documentation (see template below)
├── recommended-settings.md        # the author's parameters, quoted + mapped to llama.cpp flags
├── chat_template.jinja            # the chat template, if the author ships one
├── system-prompts/
│   ├── System_Prompt.txt          # each system prompt the author provides
│   └── ...
├── mmproj-*.gguf.info.md          # projector file info (name, size, purpose) - not the binary
└── sources.md                     # every URL used, with the date it was fetched
```

Use the exact model name from Hugging Face as the folder name so the mapping
is unambiguous.

### 3. Mirror the artifacts into `models/`

The runtime files (chat template, system prompts) must exist under
`models/` because that is where the launch scripts point at them. The `docs/`
folder keeps the authoritative copy and the provenance.

Copy, do not re-download, so the two never drift:

```bash
cp docs/models/<Model-Name>/chat_template.jinja models/
cp docs/models/<Model-Name>/system-prompts/System_Prompt.txt models/
```

### 4. Wire the parameters into the launch script

The launch script under `scripts/` must:

- use the author's recommended parameters (see `recommended-settings.md`)
- point at the mirrored template with `--chat-template-file`
- inject the system prompt through the **template**, not `--system-prompt`
  (llama-server rejects `--system-prompt` — see
  `docs/models/<Model-Name>/README.md` for the details)
- cite the measured numbers and the reason for any deviation from the card

### 5. Record the mapping in `orchestrator.sh`

Add the entry to the `MODELS[]` array, bump `MODEL_COUNT`, and make sure the
display name matches the folder name in `docs/models/`.

### 6. Verify and write down what you measured

Run the model. Record VRAM, prompt-processing speed and generation speed in
the launch script header **and** in the model's `README.md`. If a card
recommendation does not work on this hardware, document the deviation and the
measurement that justifies it — do not silently ignore the card.

---

## Directory layout

```
docs/
├── MODELS.md                          # this file - the policy
└── models/
    ├── Qwopus3.6-35B-A3B-Uncensored-Genesis-Hermes-APEX-Mini/
    │   ├── README.md
    │   ├── recommended-settings.md
    │   ├── chat_template.jinja
    │   ├── system-prompts/
    │   │   ├── System_Prompt_Creative.txt
    │   │   └── System_Prompt_Coding.txt
    │   └── sources.md
    └── Qwopus3.6-35B-A3B-Uncensored-Genesis-Hermes-APEX-Maxi/
        └── ... (same structure)
```

---

## Rules

1. **Quote the author.** `recommended-settings.md` shows the author's wording
   next to the flag that implements it. Do not paraphrase away the original.
2. **Never lose the source.** `sources.md` records the URL and the date
   fetched for every file. A template with no provenance is worthless offline.
3. **Deviations must be justified by measurement**, and the measurement goes
   in the launch script and in `README.md`.
4. **Templates are mirrored, not duplicated.** One source of truth in
   `docs/models/`, one working copy in `models/`.
5. **Do not commit binaries.** `mmproj-*.gguf` is 899 MB. Record its name,
   size and SHA256 in `mmproj-*.gguf.info.md` instead.
6. **When you update a model, update its folder.** Docs and runtime ship
   together.

---

## Current status

| # | orchestrator.sh entry | Model | Docs folder |
|---|---|---|---|
| 2 | Nanbeige-4.1-3B-Q6_K | Nanbeige-4.1-3B | [QWEN36_35B_UD_Q6_XL_OPTIMIZATION](QWEN36_35B_UD_Q6_XL_OPTIMIZATION.md) (benchmarked, llama-bench tg32 94.7 t/s, factcheck 23/24) |
| 4 | LFM2.5-24B-A2B-Uncensored-AD | LFM2.5-24B-A2B | [QWEN36_35B_UD_Q6_XL_OPTIMIZATION](QWEN36_35B_UD_Q6_XL_OPTIMIZATION.md) (benchmarked, live 44.8 t/s, factcheck 24/24) |
| 5 | Holo-3.1-4B-Q6_K | Holo-3.1-4B | benchmarked in [QWEN36_35B_UD_Q6_XL_OPTIMIZATION](QWEN36_35B_UD_Q6_XL_OPTIMIZATION.md) (llama-bench tg32 76.56 t/s, factcheck 24/24) |
| 6 | FLUX.3 Image Klein | FLUX.3 | n/a (image) |
| 7 | Qwen-Image-2.1-UC | Qwen-Image-2.1 | n/a (image) |
| 8 | RealVisXL_V5.0_fp32 | RealVisXL V5.0 | n/a (image) |
| 9 | Juggernaut-XI-byRunDiffusion | Juggernaut-XI | n/a (image) |
| 10 | LTX-2.3 Video | LTX-2.3 | n/a (video) |
| 11 (retired) | Qwopus3.6-35B-A3B-Genesis-APEX-Maxi | Qwopus3.6-35B-A3B (Hermes, APEX Maxi) | [Hermes3.6-35B-A3B](models/Qwopus3.6-35B-A3B-Uncensored-Genesis-Hermes-APEX-Maxi/) |
| 12 | Ternary-Bonsai-2-27B-Uncensored-Heretic-PQ2_0 | Ternary-Bonsai-2-27B | benchmarked (llama-bench via Prism fork, factcheck 23/24*) |
| 13 (retired) | Qwopus3.6-35B-A3B-Genesis-APEX-Mini | Qwopus3.6-35B-A3B (Hermes, APEX Mini) | [Hermes3.6-35B-A3B](models/Qwopus3.6-35B-A3B-Uncensored-Genesis-Hermes-APEX-Mini/) |
| 15 | Qwopus3.6-35B-A3B-APEX-Mini-Coder-Thinking | Qwopus3.6-35B-A3B (Hermes, APEX Mini) | [Hermes3.6-35B-A3B](models/Qwopus3.6-35B-A3B-Uncensored-Genesis-Hermes-APEX-Mini/) |
| 16 | Qwopus3.6-35B-A3B-APEX-Maxi-Creative | Qwopus3.6-35B-A3B (Hermes, APEX Maxi) | [Hermes3.6-35B-A3B](models/Qwopus3.6-35B-A3B-Uncensored-Genesis-Hermes-APEX-Maxi/) |
| 17 | Qwopus3.6-35B-A3B-APEX-Maxi-Coder-Thinking | Qwopus3.6-35B-A3B (Hermes, APEX Maxi) | [Hermes3.6-35B-A3B](models/Qwopus3.6-35B-A3B-Uncensored-Genesis-Hermes-APEX-Maxi/) |
| 18 | Qwopus3.6-35B-A3B-APEX-Maxi-Generalist | Qwen3.6-35B-A3B (Hermes, APEX Maxi) | [Hermes3.6-35B-A3B](models/Qwopus3.6-35B-A3B-Uncensored-Genesis-Hermes-APEX-Maxi/) |
| 19 | Qwopus3.6-35B-A3B-APEX-Mini-Generalist | Qwen3.6-35B-A3B (Hermes, APEX Mini) | [Hermes3.6-35B-A3B](models/Qwopus3.6-35B-A3B-Uncensored-Genesis-Hermes-APEX-Mini/) |
| 20 | Qwopus3.6-35B-A3B-APEX-Maxi-Generalist-THINKING | Qwen3.6-35B-A3B (Hermes, APEX Maxi) | [Hermes3.6-35B-A3B](models/Qwopus3.6-35B-A3B-Uncensored-Genesis-Hermes-APEX-Maxi/) |
| 21 | Qwopus3.6-35B-A3B-APEX-Mini-Generalist-THINKING | Qwen3.6-35B-A3B (Hermes, APEX Mini) | [Hermes3.6-35B-A3B](models/Qwopus3.6-35B-A3B-Uncensored-Genesis-Hermes-APEX-Mini/) |
| 22 | Qwopus3.6-35B-A3B-APEX-Maxi-Creative (256K) | Qwopus3.6-35B-A3B (Hermes, APEX Maxi) | [Hermes3.6-35B-A3B](models/Qwopus3.6-35B-A3B-Uncensored-Genesis-Hermes-APEX-Maxi/) |
| 24 | Qwen3.8-27B-NEO-CODER-MAX (128K) | Qwen3.8-27B (DavidAU NEO-CODER MAX) | [QWEN38_27B_NEOCODER_MAX_128K](QWEN38_27B_NEOCODER_MAX_128K.md) |
| 25 | Qwen3.8-27B-NEO-CODER-MAX (64K Balanced) | Qwen3.8-27B (DavidAU NEO-CODER MAX) | [QWEN38_27B_BENCHMARK_FINDINGS](QWEN38_27B_BENCHMARK_FINDINGS.md) |
| 26 | Qwen3.8-27B-NEO-CODER-MAX (256K) | Qwen3.8-27B (DavidAU NEO-CODER MAX) | [QWEN38_27B_256K_BENCHMARKS](QWEN38_27B_256K_BENCHMARKS.md) |
| 27 | Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0 (256K) | Ternary Bonsai 2.5 27B (AtomicChat PTQ1_0) | [models/Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0](models/Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0/) |
| 31 | Qwen4-35B-A3B-Uncensored (256K + vision) | Qwen4-35B-A3B-Uncensored (OpenUncensored Q4_K_L; qwen4exp) | [models/Qwen4-35B-A3B-Uncensored](models/Qwen4-35B-A3B-Uncensored/) + [QWEN4_35B_A3B_UNCENSORED](QWEN4_35B_A3B_UNCENSORED.md) |

Entries 15-17 are thin profiles on top of the generalist engine - they share
the model folder and differ only in sampling, reasoning mode and system prompt.
Entry 14 (Mini Creative 128K) was removed earlier; entry 23 (Mini Creative
256K) was removed on 2026-11-24 (see
[`QWOPUS_256K_HALLUCINATION_ASSESSMENT.md`](QWOPUS_256K_HALLUCINATION_ASSESSMENT.md)).

### Retired entries (11 and 13)

On 2026-11-13 the "Legacy" profiles (entries 11 and 13) were **removed from
the menu**. They now behave identically to the generalist (entries 18 and 19)
and only differ by the alias, so they were redundant. Their scripts were moved
to `scripts/legacy/` and kept as thin wrappers so old invocations, aliases,
documentation and muscle memory keep working. The only reason to prefer them
is the low-VRAM mode:
`MOE_CACHE_MIB=0 LOAD_MODE=mmap bash scripts/legacy/run_qwopus3.6-35b_a3b_mini_128k.sh`.

> **Updated 2026-11-13.** Entries 11 and 13-17 are no longer independent
> copies of the launch line. They are thin profiles on top of the generalist
> engine (`run_qwopus3.6-35b_a3b_{mini,maxi}_128k_generalist.sh`): they add a
> persona template and a thinking mode, and inherit the generalist's sampling.
> The card's `min_p=0.0 / presence_penalty=disabled / seed=42` combination is
> what produced the repetition complaints, so it is no longer used anywhere in
> this family. The legacy entries keep their names, their aliases and their
> menu numbers. See
> [`QWOPUS36_GENERALIST_PROFILE.md`](QWOPUS36_GENERALIST_PROFILE.md) → "The
> profile family".

Entries 18-21 are the **generalist profiles**: a fourth variant of the same two
models, tuned and tested on 2026-11-13 for OpenAI-compatible agents (Hermes)
on a 12 GB card. They deliberately deviate from the card on three sampling
values (`min_p 0.05`, `presence_penalty 1.0`, no fixed seed) to remove the
repetition triggers documented upstream. Full derivation, test evidence and
the lessons learned: **[`QWOPUS36_GENERALIST_PROFILE.md`](QWOPUS36_GENERALIST_PROFILE.md)**.

Entry 22 is the **256K Maxi** operating point: the same generalist sampling at
`-c 262144`, with a different memory recipe (`--n-cpu-moe 33`, no MoE cache,
`-b 1024 -ub 512`, `-lm mmap`). It was verified with Hermes Agent at the full
window on 2026-11-18; Hermes must set `context_length: 262144` (or leave it
unset) or it caps itself at 128K. Details:
**[`models/Qwopus3.6-35B-A3B-Uncensored-Genesis-Hermes-APEX-Maxi/HERMES_AGENT_256K.md`](models/Qwopus3.6-35B-A3B-Uncensored-Genesis-Hermes-APEX-Maxi/HERMES_AGENT_256K.md)**.

### Menu groups

`orchestrator.sh` renders the model list in two sections. The `MODELS[]`
entry gained two optional fields:

```
MODELS[n]="Display name|script.sh|log.log|context|ENV=VALUE|GROUP"
```

- field 5 (optional) - `KEY=value` pairs exported to the script before launch
  (used by `THINKING=1`)
- field 6 (optional) - the menu group; entries with `GENERALIST` are listed
  first under their own header, everything else follows under "OTHER PROFILES"

The number you type is always the `MODELS[]` key, so the numbering never
changes when entries are re-grouped.

### Color-coded tags

Each Qwopus entry carries a 7th field with space-separated tag letters, rendered
in color by `color_tags()` in the menu:

| Tag | Color | Meaning |
|---|---|---|
| `[T]` | green | thinking on by default |
| `[A]` | red | agent-optimized (Hermes-ready, non-repetitive, fast) |
| `[C]` | yellow | chat / roleplay optimized (persona injected, Open WebUI friendly) |
| `[L]` | dim | legacy alias (identical to the generalist, kept for continuity) |

Entries can carry more than one tag (e.g. `[A] [T]`). The tags are also used in
the one-line descriptions ("RECOMMENDED", "as 18 but thinking ON", etc.).

> **Parsing note.** `read` assigns the remainder of the line to the *last*
> variable, so the launch path must read all seven fields. Reading six would
> leave the tag field glued to the note.

The Qwopus3.6-35B-A3B family also has a **source-repository** folder,
[`models/Qwopus3.6-35B-A3B-Uncensored-Genesis-MTP/`](models/Qwopus3.6-35B-A3B-Uncensored-Genesis-MTP/),
which holds the author's model card verbatim plus every file the author
publishes for the model.

---

## Automation

`scripts/fetch_model_docs.py` performs steps 1-3 automatically:

```bash
python3 scripts/fetch_model_docs.py --repo <user>/<name> --name "Exact Model Name"
```

It lists the repo, extracts the card, downloads the `.jinja` template and
the `System_Prompt*.txt` files, writes `sources.md` with provenance and
SHA256s, and mirrors the runtime files into `models/`.

It does **not** invent settings. Anything the author did not publish is
recorded as absent. `README.md` and `recommended-settings.md` still need to
be written by hand — the script prints a reminder.

`scripts/build_qwopus_templates.py` regenerates the patched templates that
inject a default system prompt (llama-server has no `--system-prompt`).

`scripts/test_llm_profile.py` validates a running profile: repetition loops,
tool-call loops, multi-turn memory and long-context handling. Run it after any
sampling change.

```bash
python3 scripts/test_llm_profile.py --url http://127.0.0.1:8080
```

---

## Related

- `docs/ORCHESTRATOR_GUIDE.md` - the orchestrator itself
- `docs/HERMES36_GENESIS_CONFIG_GUIDE.md` - the older, deeper dive into one
  model's llama.cpp behaviour (kept because it documents the `--jinja` /
  `--reasoning` mechanics that still apply)
