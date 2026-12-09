# Quick Reference Card
**Local AI - Apple M4 (16GB) - Quality-First Configuration**

---

## Master Launcher
```bash
cd ${HOME}/Local_AI
./master.sh
```
All four model options (1-4) start a **web server at http://127.0.0.1:8080** in the background.
Selecting a different model stops the running one first; `k` stops it manually and frees port 8080.
Server logs: `benchmark_scripts/logs/server_run_<script>.log`.

---

## Direct Model Launch (web server on 127.0.0.1:8080)
```bash
# Gemma-4-E4B (Chat/Reasoning)
./scripts/run_gemma4_q6k.sh

# Nemotron-3.5-Bolt (Coding/Tools)
./scripts/run_nemotron_bolt_q4km.sh

# Qwythos-9B (Long Context 1M)
./scripts/run_qwythos_9b_q6k.sh

# Bonsai-27B (Extreme Quant PQ2_0) — requires Prism fork, 32k ctx
./scripts/run_bonsai_27b_pq2_prism.sh

# FLUX.3 Image Klein — image gen/edit, sd.cpp Metal, UI at http://127.0.0.1:7860
./scripts/run_flux3_klein.sh
```

---

## Benchmark Suite
```bash
# Full quality benchmark (all models)
./benchmark_scripts/run_quality_benchmarks.sh

# Quantization ladder (Q8→Q2) — BLOCKED: need original f16 models
# ./benchmark_scripts/quantization_comparison.sh

# Thermal/sustained 30min
./benchmark_scripts/thermal_sustained.sh

# Needle-in-haystack retrieval
./benchmark_scripts/needle_haystack.sh

# Bonsai PQ2_0 on Prism (batch/KV/FA + factuality/toolcall + 32k memory safety)
./benchmark_scripts/run_bonsai_prism_benchmark.sh
./benchmark_scripts/run_bonsai_sampling_benchmark.sh
./benchmark_scripts/run_bonsai_config_confirm.sh
```

---

## Key Paths
| Component | Path |
|-----------|------|
| llama.cpp server | `${HOME}/Local_AI/llama.cpp/build/bin/llama-server` |
| Prism llama.cpp server (Bonsai PQ2_0) | `${HOME}/Local_AI/llama.cpp-prism/build/bin/llama-server` |
| Web UI / OpenAI API | `http://127.0.0.1:8080` |
| Models | `${HOME}/Local_AI/models/` |
| Scripts | `${HOME}/Local_AI/scripts/` |
| Benchmarks | `${HOME}/Local_AI/benchmark_scripts/` |
| Results | `${HOME}/Local_AI/benchmark_scripts/results/` |
| **128k optimum study** | `benchmark_scripts/results/llamacpp-128k/` (`SUMMARY.md`, `RECOMMENDATION.md`, `Plan.md` at `benchmark_scripts/Plan.md`) |
| Logs | `${HOME}/Local_AI/benchmark_scripts/logs/` |
| Docs | `${HOME}/Local_AI/docs/` |

---

## Quality-First Defaults (All Models)
```bash
-c 131072        # 128k context; PREFER HIGHER for models supporting >=256k IF accuracy holds
                 # (granite x2 ->262144/1M; Qwythos->262144 cap/1M; Holo->262144; LFM->128000; Gemma->131072; Nemotron->65536+RoPE; Bonsai->32768)
                 # verify factuality+PPL@cCTX+KLD+NIH+memory at higher ctx (no accuracy regression); see benchmark_scripts/results/llamacpp-128k
-t 4             # M4 has 4 Performance cores; measured small effect. repo launchers use t=6; Bonsai uses t=4; re-confirm -r5
-tb 4            # threads-batch (P-cores); often higher for PP
-b 2048 / -ub 512 # Batch/microbatch (measured; Bonsai same)
-ngl 99          # Full Metal GPU offload
-fa on           # Flash Attention ON (accuracy-safe + REQUIRED for KV-quant)
-ctk q8_0 -ctv q8_0  # KV-cache quant q8_0: ~accuracy-neutral + ~1/2 KV mem + not slower (f16 for absolute-max accuracy; q4_0 only if memory-bound; Bonsai PQ2_0 uses f16 KV)
-lm mlock        # Lock memory, no swap (Qwythos uses mmap on 16GB to avoid swap-freeze; historical OOM)
--reasoning off  # disable 'thinking' for highest factuality + NIH + speed (Qwythos/Bonsai keep reasoning for reasoning tasks)
--temp 0         # greedy = maximum factuality; (repo launchers use temp 0.1-1.0 serving profiles; factuality tests use temp0)
--top-p 0.9 --repeat-penalty 1.1
--no-context-shift # don't silently drop early context at long ctx
```

---

## Safety Rules (NEVER VIOLATE)
1. **MLock ALWAYS ON** (`-lm mlock`) - Prevents kernel panic on 16GB
2. **Flash Attention ON** (`-fa on`) - Required for >64k context
3. **Max context 256k** - Beyond risks OOM
4. **Monitor thermals** - 30min sustained test before production
5. **Quality > Speed** - Reject any config that hurts factuality
6. **One server at a time** - `master.sh` stops the previous model before starting another; bind is loopback-only

---

## Model Quick Specs
| Model | Size | Quant | Context | Strength | Status |
|-------|------|-------|---------|----------|--------|
| Gemma-4-E4B | 6.2GB | Q6_K | 128k/256k | Reasoning, Chat | ✅ WORKING |
| Nemotron-3.5-Bolt | 6.2GB | Q4_K_M | 128k/256k | Coding, Tools | ✅ WORKING |
| Qwythos-9B | 7.4GB | Q6_K | 128k (1M native; cap 256k+q8KV; OOM@256k+mlock) | Long Context | ⚠️ OOM at 256k+mlock |
| granite-4.0-350m | 0.46GB | Q8_0 | 128k→1M native | Hybrid Mamba-2, tiny KV, fastest | ✅ measured 2026-11-28 |
| granite-4.0-h-micro | 3.8GB | Q8_0 | 128k→256k/1M (1M OOM) | Hybrid Mamba-2, best accuracy/size | ✅ measured 2026-11-28 |
| Holo-3.1-4B | 4.0GB | Q6_K | 128k→256k native | Hybrid qwen35, multimodal | ✅ measured 2026-11-28 |
| LFM2.5-8B-A1B | 5.2GB | Q4_K_M | 128000 native | Hybrid short-conv + MoE 32/4 | ✅ measured 2026-11-28 |
| Bonsai-27B | 6.7GB | PQ2_0 | **32k max** | Extreme Compression | ✅ WORKING (Prism fork) |
| FLUX.3 Image Klein | 4.6GB + 3.4GB | Q6_K | image | Image gen / edit | ✅ Metal engine (see `FLUX3_KLEIN_MAC.md`) |

---

## Benchmark Results Summary (2026-11-24)

### Gemma-4-E4B-Q6_K
- **PP (b=8)**: 67.3 tok/s | **TG (b=8)**: 12.1 tok/s
- **PP (b=1)**: 370.4 tok/s | **TG (b=1)**: 17.9 tok/s
- **Factuality**: 9/10
- **Tool Calling**: PASS
- **256k + mlock**: PASS

### Nemotron-3.5-Bolt-Q4_K_M
- **PP (b=8)**: 79.4 tok/s | **TG (b=8)**: 15.2 tok/s
- **PP (b=1)**: 197.1 tok/s | **TG (b=1)**: 13.6 tok/s
- **Factuality**: 9/10 (honest "I don't know")
- **Tool Calling**: PASS
- **256k + mlock**: PASS

### Qwythos-9B-Q6_K
- **PP (b=8)**: 35.6 tok/s | **TG (b=8)**: 7.4 tok/s
- **PP (b=1)**: 59.7 tok/s | **TG (b=1)**: 6.9 tok/s
- **Factuality**: 9/10
- **Tool Calling**: PASS
- **256k + mlock**: FAIL (OOM)

### Bonsai-27B-PQ2_0 (Prism fork, 2026-11-24)
- **PP/TG**: 42.7 / 8.7 tok/s (b2048/ub512, FA on, f16 KV, 32k context) - back-to-back confirmed optimum
- **Factuality**: correct (thinking mode needs generous output budget)
- **Tool Calling**: PASS - both tools called with official sampling profile
- **32k + mlock memory safety**: PASS (f16 and q8_0 KV)
- **Sampling**: temp 1.0 / top-p 0.95 / top-k 20 / min-p 0.05 / repeat 1.0 (model card thinking profile)
- **Thinking**: model default `xhigh` (highest supported; the flag `--reasoning-effort xhigh` is broken in this fork and raises a Jinja exception, so it is not passed)
- **Thinking bounds**: `--reasoning-budget 8192 -n 16384`, plus `--reasoning-effort-allow xhigh,medium,low --reasoning-effort-fallback xhigh` so a client sending `high` falls back instead of erroring
- **Quantization comparison**: DEPRECATED (cannot re-quantize from quantized models)
- Reports: `bonsai_prism_quality_report_20261124_221539.md`, `bonsai_prism_sampling_report_20261124_222538.md`, `bonsai_prism_final_config_20261124_223527.md`

---

## View Results
```bash
# Latest reports
ls -la benchmark_scripts/results/

# View specific report
less benchmark_scripts/results/quality_report_20261124_142524.md
```

---

## Hardware Monitoring
```bash
# Real-time CPU freq/temp (requires sudo)
sudo powermetrics --samplers smc -i 1000

# Memory pressure
vm_stat

# Swap usage
sysctl -n vm.swapusage
```