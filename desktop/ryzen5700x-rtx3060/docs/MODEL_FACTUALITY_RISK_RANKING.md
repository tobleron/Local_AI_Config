# Fleet factuality / hallucination risk ranking

**Date:** 2026-11-25  
**Question answered:** *"Which models are less factual and prone to hallucination?"*

This is an evidence-based ranking for the models that have actually been run on
this machine. It combines the 24-question known-answer factcheck
(`docs/benchmarking-tools/factcheck_qwen38.py`, temperature 0) with the
loop-prone repetition sweep (`docs/benchmarking-tools/repsweep_qwen38.py` /
`repsweep_qwopus.py`).

**Read the caveat first.** The factcheck is a small, deterministic recall test
(arithmetic, geography, symbols, word-number traps). It is good at catching
sloppy factual answers and harness-level regressions; it is **not** a broad
hallucination benchmark. A model can score 24/24 here and still invent things
in open-ended work. Scores marked `*` had harness artifacts that were checked
by hand.

## Highest risk first

| Rank | Model / profile | Factcheck | Repetition evidence | Why it is ranked here |
|---|---|---|---|---|
| 1 | **Qwopus3.6-35B-A3B APEX-Mini-Creative 256K** (entry 23 — removed 2026-11-24) | 24/24 | `plan_list` `worst_window=2` in **all three** sets; borderline structural repeat | Weakest half of the Qwopus family, highest borderline-repeat rate, lowest VRAM headroom (11,366 / 12,288 MiB). Removed from the menu. |
| 2 | **Any Qwopus Mini/Maxi run with the author's card preset** (`min_p=0.0`, `presence_penalty=disabled`, `seed=42`) | 24/24 | **LOOP** confirmed live on the Maxi (`card_general` set) | This is a *configuration* risk, not a model defect: `min_p=0.0` disables the sampler and the fixed seed replays the failure. The shipped scripts use `min_p=0.05`, `presence=1.0`, no fixed seed. |
| 3 | **Qwen3.5-4B Claude-Opus-abliterated (Huihui)** | **18/24*** | A/B/C ok | Lowest measured factcheck score in the fleet; 4B capacity is the main constraint. The `*` artifacts were verified by hand, but this is still the weakest factual result on record. |
| 4 | **Qwen3.6-35B-A3B-UD-Q6_K_XL** | 24/24 | C config (`min_p=0`, `presence=0`) **LOOP** | Factually strong; the loop appears only when the card's `min_p=0.0` preset is used. Current script uses `min_p=0.05`, `presence=1.0`. |
| 5 | **Holo-3.1-4B** | 24/24 | B and C configs **LOOP** | Small model; loops under low-`min_p`/no-presence configs. Current script uses `min_p=0.05`, `presence=1.0`. |
| 6 | **Ternary-Bonsai-2-27B-Uncensored-Heretic-PQ2_0** | **23/24*** | C config **LOOP** | The most aggressive quant in the fleet (2-bit ternary). Structurally the highest risk of factual degradation; the one miss was a harness artifact, but low-bit weights remain a real quality trade-off. Presence penalty raised to 1.0. |
| 7 | **Nanbeige-4.1-3B-Q6_K** | **23/24*** | — | Smallest model in the fleet (3B); one harness artifact. Expect weaker recall on niche facts. `top_k` 40→20, `presence` 1.0. |

> **Re-validation in progress (2026-11-25).** The Holo, Ternary-Bonsai and
> Qwen3.6 rows above come from startup logs that predate their sampling edits
> (`min_p 0.0` / `presence 0.0` in the logs). The final configs
> (`min_p 0.05`, `presence 1.0`) are queued for a live re-test; the ranks will
> be updated if the results change.

## Lowest measured risk

| Model / profile | Factcheck | Notes |
|---|---|---|
| **Qwen3.8-27B-NEO-CODER-MAX** (128K / 64K / 256K) | **24/24** | 256K profile also passed a needle test at **231,536 tokens**; ~3.2–3.6 t/s generation. Best factual result on the machine. |
| **Qwopus3.6-35B-A3B APEX-Maxi-Creative 256K** (entry 22) | **24/24** | ~34.8 t/s; verified 256K recipe. Maxi is the stronger half of the family. |
| **LFM2.5-24B-A2B-Uncensored-AD** | **24/24*** | Live 44.8 t/s; no sampling changes needed. |
| **Qwopus generalist profiles** (entries 18–21) | not re-run | The generalist sampling (`min_p 0.05`, `presence 1.0` / `1.25` thinking) is the fix that removed the family's repetition trigger; see `QWOPUS36_GENERALIST_PROFILE.md`. |

## Not rankable yet

These have **no live factcheck** because their model files are incomplete or
absent (downloads were stopped on 2026-11-25 at the user's request):

- Qwen3.5-35B-A3B-UD-Q6_K_XL (23.4% downloaded)
- GLM-4.7-Flash-REAP-23B-A3B-Q4_K_M (45.3%)
- gemma-4-26B-A4B-it-UD-Q6_K (50.7%)
- Qwen3.5-9B-Uncensored-HauhauCS-Aggressive-Q6_K (84.8%)
- gemma-4-26B-A4B-it-Claude-Opus-Distill.q4_k_m (absent)

Do not treat "untested" as "safe" or "unsafe". The 9B null-space abliterated
file *is* complete and its validation is queued; its result will be added here.

## Legacy scripts with the old preset (not in the menu)

Two complete model files still have launch scripts with the pre-fix sampling.
Do not use them as-is; the menu entries above serve the current models with
`min_p 0.05` and a presence penalty.

| Script | Model | Old preset |
|---|---|---|
| `run_qwopus3.6-35b_a3b_maxi_256k.sh` | Qwopus Maxi (same GGUF as entry 22) | temp 0.7, top_p 0.9, **min_p 0.0**, no presence penalty, repeat 1.05 |
| `run_qwythos-9b-claude-mythos-5-1m_q6k.sh` | Qwythos 9B (not in the menu) | temp 0.7, top_p 0.9, **min_p 0.0**, no presence penalty, repeat 1.05 |

`run_locooperator-4b.sh` and `run_qwen3_14b_max_context.sh` also carry
`min_p=0.0`, but their model files are absent, so they cannot start.

## What actually drives the risk

1. **Repetition, not just wrong facts.** Most user-visible "hallucination" in
   this fleet has been loops and repeated structure caused by `min_p=0.0` and
   disabled presence penalty. The fix is uniform: `min_p 0.05`,
   `presence_penalty 1.0` (1.25 for thinking), no fixed seed.
2. **Size and quantisation.** The 3B/4B models and the 2-bit ternary model sit
   at the bottom of the factual table; the 24B–35B Q6/Q4 models and the 27B
   Qwen3.8 sit at the top.
3. **"Uncensored" is not the same as "unfactual".** The uncensored Qwopus Maxi
   and Qwen3.8 both scored 24/24. Refusal behaviour and factual accuracy are
   separate axes; rank by measured evidence, not by the label.
4. **The sampling preset matters as much as the weights.** The same Qwopus
   Maxi goes from `ok` to `LOOP` by changing only `min_p`/`presence`.

## Related

- `docs/QWOPUS_256K_HALLUCINATION_ASSESSMENT.md` — the live 256K Qwopus runs.
- `docs/QWOPUS_HALLUCINATION_CANDIDATES.md` — the Qwopus-specific short list.
- `docs/QWEN36_35B_UD_Q6_XL_OPTIMIZATION.md` — the batch factcheck/repsweep table.
- `docs/QWEN38_27B_256K_BENCHMARKS.md` — 24/24 + 231K needle evidence.
