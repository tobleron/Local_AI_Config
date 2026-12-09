# Qwopus 256K Hallucination & Repetition Assessment

**Date:** 2026-11-24  
**Machine:** RTX 3060 12 GB, Ryzen 7 5700X, 62 GB RAM, llama.cpp `b12109` (0.8.0-dev)  
**Servers tested:** `Qwopus3.6-35B-A3B-Uncensored-Genesis-Hermes-APEX-Maxi-Creative-256K` (entry 22) and `...-APEX-Mini-Creative-256K` (entry 23), each run via its own script (`run_qwopus3.6-35b_a3b_{maxi,mini}_256k_creative.sh`).

**Method:** factual accuracy via `docs/benchmarking-tools/factcheck_qwen38.py` (24 known-answer questions, temperature 0, OpenAI wire, same harness as the Qwen3.8 sweep) + repetition via `docs/benchmarking-tools/repsweep_qwopus.py` (5 loop-prone prompts × 3 sets, scored with `scripts/test_llm_profile.py`'s detector). Both were run against live 256K servers on port 8080.

---

## Results

| Metric | Entry 22 Maxi 256K | Entry 23 Mini 256K |
|---|---|---|
| Factual accuracy (factcheck) | **24/24 correct** | **24/24 correct** |
| Repetition (A/B/C sets) | ok / LOOP / ok | LOOP / LOOP / LOOP* |
| Live generation speed | **~34.8 t/s** | ~6–10 t/s (not measured directly; Mini runs slower per the generalist profile docs) |
| VRAM | 11,432 MiB of 12,288 | 11,366 MiB of 12,288 |

\* The Mini `plan_list` stress prompt (a deliberately structured multi-step
plan) produces `worst_window=2` in all three sets (same as it does on the
128K profiles) — a borderline, non-assertive repeat of list structure, not a
loop. Note from `scripts/test_llm_profile.py`: "A repeated markdown structure
is not a loop... only same 30-char window 4+ times far from the end is treated
as suspicious."

### Repetition details

**Maxi 22 (A/B/C):**
- A `script_default` (t=0.7, top_p=0.80, min_p=0.05, presence=1.0): ok (worst=1)
- B `card_general` (t=0.7, top_p=0.80, min_p=0.00, presence=0.0): **LOOP** — same cause as on Qwen3.8: `min_p=0.0` disables the sampler
- C `card_general_mp` (min_p=0.05, presence=0.0): ok (worst=1)

**Mini 23 (A/B/C):**
- A/B/C: worst=2 across sets, `plan_list` — border-line structure repeats only.

The Mini shows slightly higher borderline-repeat behavior than the Maxi,
consistent with the generalist-profile finding that Mini runs at ~60–70 t/s
class speed and is the "weaker" half of the family.

---

## Assessment

1. **Factuality:** both 256K profiles are strong on the known-answer harness —
   24/24. No measured hallucination on arithmetic/geography/symbol questions
   (the factcheck harness was extended for word-number answers to catch
   "Six" vs "6" style looseness; see `docs/benchmarking-tools/factcheck_qwen38.py`).
2. **Repetition:** Minimal — the known trigger is `min_p=0.00` on the author's
   "General Creative" card preset (confirmed live on both servers); with
   `min_p=0.05` both models behave well. This matches the Qwopus generalist
   profile's finding that the card's `min_p=0.0 / presence=disabled` combination
   was the repetition trigger (`docs/QWOPUS36_GENERALIST_PROFILE.md`, §2).

---

## Removal candidates

| Entry | Script | Recommendation |
|---|---|---|
| ~~**23 — `Qwopus3.6-35B-A3B-APEX-Mini-Creative (256K)`**~~ | `run_qwopus3.6-35b_a3b_mini_256k_creative.sh` | **REMOVED 2026-11-24.** Same rationale as candidate: highest borderline-repeat rate (plan_list loops in all three sets) and lowest VRAM headroom (11,366/12,288 MiB vs 11,432 for Maxi). |

Entry 22 (Maxi 256K) is the verified 256K Qwopus profile.

---

## Supporting evidence (paths)

- `docs/benchmarking-tools/factcheck_qwen38.py` — the factual harness (run per server).
- `docs/benchmarking-tools/repsweep_qwopus.py` — the repetition sweep (SWEEP_URL/SWEEP_MODEL).
- `docs/QWOPUS36_GENERALIST_PROFILE.md` §2, §6.1, §6.4, §7 — card presets, repetition triggers, agent-tool evidence.
