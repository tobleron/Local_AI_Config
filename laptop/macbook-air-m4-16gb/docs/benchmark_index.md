# Benchmark Results Index
**Auto-generated index of all benchmark runs**

---

## Spark X2.6-4B GGUF vs MLX context matrix (2026-12-03)

| Report | Scope | Status |
|--------|-------|--------|
| spark_matrix_benchmark.md | GGUF 64K/128K/256K vs MLX 64K/128K/256K — factuality, reasoning, stability, tok/s, memory | COMPLETE — raw JSON in benchmark_scripts/results/spark_matrix_*.json |
| spark_mlx_diagnostic_sweep.sh | MLX repetition/long-context sweep — sampling, thinking, prefill, prompt cache, 64/128/256K, cache layout | READY — not run yet; output in benchmark_scripts/results/spark_mlx_sweep_* |

---

## Quality Benchmarks (run_quality_benchmarks.sh)

| Date | Report | Models Tested | Status |
|------|--------|---------------|--------|
| 2026-11-24 | quality_report_20261124_142524.md | Gemma, Nemotron, Qwythos | COMPLETE (Bonsai failed to load on stock llama.cpp) |
| 2026-11-24 | bonsai_prism_quality_report_20261124_221539.md | Bonsai (Prism) | COMPLETE - 32k, factuality, toolcall, memory safety |
| 2026-11-24 | bonsai_prism_sampling_report_20261124_222538.md | Bonsai (Prism) | COMPLETE - sampling profiles + microbatch |
| 2026-11-24 | bonsai_prism_final_config_20261124_223527.md | Bonsai (Prism) | COMPLETE - back-to-back config confirmation |

---

## Quantization Comparisons (quantization_comparison.sh) — DEPRECATED

| Date | Report | Models Tested | Status |
|------|--------|---------------|--------|
| 2026-11-24 | N/A | None | DEPRECATED — blocked; cannot re-quantize from quantized models |

---

## Thermal/Sustained Tests (thermal_sustained.sh)

| Date | Report | Duration | Models | Status |
|------|--------|----------|--------|--------|
| 2026-11-24 | thermal_sustained_20261124_1617xx.md | 30 min | Gemma, Nemotron, Qwythos | RUNNING (background) |

---

## Needle-in-Haystack (needle_haystack.sh)

| Date | Report | Contexts Tested | Models | Status |
|------|--------|-----------------|--------|--------|
| 2026-11-24 | needle_haystack_20261124_151218.md | 64k, 128k, 256k | Gemma, Nemotron, Qwythos | PARTIAL — Gemma/Qwythos thinking mode blocks completion |

---

## Per-Model Summary (Latest)

### Gemma-4-E4B-Q6_K_P
| Metric | Value | Target | Status |
|--------|-------|--------|--------|
| PP (128k, b=8) | 67.3 tok/s | >50 tok/s | ✅ PASS |
| TG (128k, b=8) | 12.1 tok/s | >30 tok/s | ❌ BELOW |
| PP (128k, b=1) | 370.4 tok/s | >50 tok/s | ✅ PASS |
| TG (128k, b=1) | 17.9 tok/s | >30 tok/s | ❌ BELOW |
| PPL (WikiText-2) | TBD | <5.0 | PENDING |
| Factuality | 9/10 | 10/10 | ⚠️ CLOSE |
| Tool Calling | PASS | N/A | ✅ PASS |
| Needle 128k | N/A* | 100% | BLOCKED* |
| Needle 256k | N/A* | 100% | BLOCKED* |
| Thermal 30min | RUNNING | Stable | RUNNING |

*Model enters thinking mode, doesn't complete answer

### Nemotron-3.5-Bolt-E4B-Q4_K_M
| Metric | Value | Target | Status |
|--------|-------|--------|--------|
| PP (128k, b=8) | 79.4 tok/s | >50 tok/s | ✅ PASS |
| TG (128k, b=8) | 15.2 tok/s | >30 tok/s | ❌ BELOW |
| PP (128k, b=1) | 197.1 tok/s | >50 tok/s | ✅ PASS |
| TG (128k, b=1) | 13.6 tok/s | >30 tok/s | ❌ BELOW |
| PPL (WikiText-2) | TBD | <5.0 | PENDING |
| Factuality | 9/10 | 10/10 | ⚠️ CLOSE |
| Tool Calling | PASS | 100% | ✅ PASS |
| Coding (HumanEval) | TBD% | >60% | PENDING |
| Needle 128k | PASS | 100% | ✅ PASS |
| Needle 256k | PASS | 100% | ✅ PASS |
| Thermal 30min | PENDING | Stable | PENDING |

### Qwythos-9B-Q6_K
| Metric | Value | Target | Status |
|--------|-------|--------|--------|
| PP (128k, b=8) | 35.6 tok/s | >40 tok/s | ❌ BELOW |
| TG (128k, b=8) | 7.4 tok/s | >25 tok/s | ❌ BELOW |
| PP (128k, b=1) | 59.7 tok/s | >40 tok/s | ✅ PASS |
| TG (128k, b=1) | 6.9 tok/s | >25 tok/s | ❌ BELOW |
| PPL (WikiText-2) | TBD | <5.0 | PENDING |
| Factuality | 9/10 | 10/10 | ⚠️ CLOSE |
| Needle 64k | N/A* | 100% | BLOCKED* |
| Needle 128k | N/A* | 100% | BLOCKED* |
| Needle 256k | N/A* | 100% | BLOCKED* |
| Thermal 30min | PENDING | Stable | PENDING |

*Model enters thinking mode, doesn't complete answer

### Ternary-Bonsai-27B-PQ2_0 (Prism fork)
| Metric | Value | Target | Status |
|--------|-------|--------|--------|
| PP (b2048/ub512, FA on, f16 KV) | 42.7 tok/s | >20 tok/s | ✅ PASS |
| TG (b2048/ub512, FA on, f16 KV) | 8.7 tok/s | >15 tok/s | ⚠️ BELOW |
| PPL (WikiText-2) | N/A | <8.0 | NOT RUN |
| Factuality | PASS (>7/10) | >7/10 | ✅ PASS |
| Tool Calling | PASS (both tools) | 100% | ✅ PASS |
| Needle 32k | N/A | >90% | NOT RUN |
| Thermal 30min | N/A | Stable | NOT RUN |
| Memory safety 32k + mlock | PASS | PASS | ✅ PASS |
| **Sampling** | temp 1.0 / top-p 0.95 / top-k 20 / min-p 0.05 / rep 1.0 | - | ✅ MODEL CARD |

---

## Quantization Ladder Results (Latest)

### Gemma-4-E4B
| Quant | Size | PPL | Factuality | Speed | Quality Retention |
|-------|------|-----|------------|-------|-------------------|
| Q8_0 | TBD | TBD | TBD | TBD | 100% (ref) |
| Q6_K | 6.2GB | TBD | TBD | TBD | TBD% |
| Q5_K_M | TBD | TBD | TBD | TBD | TBD% |
| Q4_K_M | TBD | TBD | TBD | TBD | TBD% |
| Q3_K_S | TBD | TBD | TBD | TBD | TBD% |
| Q2_K | TBD | TBD | TBD | TBD | TBD% |

### Nemotron-3.5-Bolt-E4B
| Quant | Size | PPL | Factuality | Tool Call | Quality Retention |
|-------|------|-----|------------|-----------|-------------------|
| Q8_0 | TBD | TBD | TBD | TBD | 100% (ref) |
| Q6_K | TBD | TBD | TBD | TBD | TBD% |
| Q5_K_M | TBD | TBD | TBD | TBD | TBD% |
| Q4_K_M | 6.2GB | TBD | TBD | TBD | TBD% |
| Q3_K_S | TBD | TBD | TBD | TBD | TBD% |
| Q2_K | TBD | TBD | TBD | TBD | TBD% |

### Qwythos-9B
| Quant | Size | PPL | Factuality | Needle 256k | Quality Retention |
|-------|------|-----|------------|-------------|-------------------|
| Q8_0 | TBD | TBD | TBD | TBD | 100% (ref) |
| Q6_K | 7.4GB | TBD | TBD | TBD | TBD% |
| Q5_K_M | TBD | TBD | TBD | TBD | TBD% |
| Q4_K_M | TBD | TBD | TBD | TBD | TBD% |
| Q3_K_S | TBD | TBD | TBD | TBD | TBD% |
| Q2_K | TBD | TBD | TBD | TBD | TBD% |

### Bonsai-27B
| Quant | Size | PPL | Factuality | Coherence | Quality Retention |
|-------|------|-----|------------|-----------|-------------------|
| Q8_0 | TBD | TBD | TBD | TBD | 100% (ref) |
| Q6_K | TBD | TBD | TBD | TBD | TBD% |
| Q5_K_M | TBD | TBD | TBD | TBD | TBD% |
| Q4_K_M | TBD | TBD | TBD | TBD | TBD% |
| Q3_K_S | TBD | TBD | TBD | TBD | TBD% |
| Q2_K | TBD | TBD | TBD | TBD | TBD% |
| **PQ2_0** | **6.7GB** | N/A | PASS | PASS | WORKING (Prism fork) |

---

## 128k-context accuracy+speed optimization (2026-11-28, Apple M4/16GB, llama.cpp b1-2a48778)
**Full study:** `benchmark_scripts/Plan.md` · `results/llamacpp-128k/SUMMARY.md` · `results/llamacpp-128k/RECOMMENDATION.md`.
**Reproducible drivers:** `benchmark_scripts/bench_model_128k.sh`, `quick_sweep.sh`, `kv_fa_threads.sh`. **`[night]` queue in SUMMARY §7 / Plan §8.**

New models fully measured (speed@short + speed@d128k + mem@131072 + PPL@c512 + KLD-base + factuality@temp0 + `--reasoning off` + KV(f16/q8_0/q4_0) + FA + threads):
- **granite-4.0-350m-UD-Q8_K_XL** (Q8_0, hybrid, 1M): pp512 ~2100 / tg128 ~100; tg@d131072 ~60; KV@128k f16 512MiB; **q8_0 KV accuracy-neutral; q4_0 small hit**; PPL@c512(32) ~20.7; 10/10 + honest IDK
- **granite-4.0-h-micro-UD-Q8_K_XL** (Q8_0, hybrid, 1M; 1M OOM→256k): pp512 ~329 / tg128 ~19.8; tg@d ~13.8; KV@128k f16 1GiB; q8_0 ~no loss / q4_0 small hit; PPL@c512 ~9.2-10.1; 10/10 (Tokyo caveat)
- **Holo-3.1-4B.Q6_K** (qwen35 hybrid, 256k): pp512 ~261 / tg128 ~22; PPL@c512 ~8.5; q8_0 ~no loss / q4_0 small hit; `--reasoning off`
- **LFM2.5-8B-A1B…Q4_K_M** (lfm2moe hybrid+MoE32/4, **128000**): pp512 ~433 / tg128 ~50 (noisy; own clean ~80.6); PPL@c512 ~15.3; q8_0 ~no loss / q4_0 small hit
**Stock-model gap-fill:** Gemma-4-E4B / Nemotron-Bolt / Qwythos-9B + `--reasoning off` + q8_0 KV + FA + temp0 + 128k → factuality preserved; **`--reasoning off` fixes Gemma/Qwythos thinking-mode NIH block**; Nemotron native 64k (128k needs RoPE+verify `[night]`); Qwythos 1M-yarn cap +q8KV `[night]`. Bonsai `[!]` weights absent (historical + Prism).
**Global accuracy-preserving speed:** `-ngl 99 -fa on -lm mlock -t4 -b2048 -ub512 -ctk q8_0 -ctv q8_0 -np1 --reasoning off`, temp0 factuality; **KV-quant needs FA on**; PPL not cross-model comparable + `--chunks`-sensitive; **prefer ≥256k where supported + verify accuracy unchanged**; `llama-bench -d` expensive `-r1`.

---

## Update Procedure
After each benchmark run:
1. Fill in the tables above with actual values
2. Update `docs/findings_template.md` with detailed analysis
3. Note any config changes in this index
4. Date each entry