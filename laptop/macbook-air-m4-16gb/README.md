# macbook-air-m4-16gb — Apple M4 (16 GB)

Optimized local llama.cpp / MLX parameters for this MacBook Air, with benchmark proof. Copy a
`scripts/run_*.sh` if your machine matches; the numbers in `docs/` are measured here.

## Hardware

| Component | Spec |
|---|---|
| Model | MacBook Air (Mac16,12) |
| Chip | Apple M4 — 10 cores (4 performance + 6 efficiency) |
| Memory | 16 GB unified |
| OS | macOS 27.2.1 |
| Engines | `llama.cpp` (Metal), `llama.cpp-prism` (Bonsai PQ2_0), `sdcpp` (FLUX), `Spark-MLX-LLM` (MLX) |

The 16 GB ceiling drives the safety rules: `-lm mlock`, `-fa on`, context ≤ 256k, one server at a time.

## Menu mapping (current `master.sh` = 12 entries)

| Model (menu) | Script | Notes |
|---|---|---|
| Gemma-4-E4B-Q6_K_P | `run_gemma4_q6k.sh` | Chat/reasoning, 128k |
| Nemotron-3.5-Bolt-E4B-Q4_K_M | `run_nemotron_bolt_q4km.sh` | Coding/tools, 64k |
| FLUX.3-Image-Klein-Q6_K | `run_flux3_klein.sh` | Image (sd.cpp Metal, loopback :7860) |
| LFM2.5-8B-A1B-Hermes-GTAPv3 | `run_lfm8b_gtap.sh` | Fast agentic, ~80 tok/s |
| Holo-3.1-4B-Q6_K | `run_holo_3b1_4b_q6k.sh` | Qwen35 256k, text only |
| Granite-4.0-H-350M | `run_granite_4_350m.sh` | Tiny, 1M native |
| Granite-4.0-H-Micro | `run_granite_4_h_micro.sh` | 3.2B hybrid, 256k cap |
| Spark-X2.6-4B-128K-Q8 | `run_spark_x26_4b_128k_q8.sh` | 10/10 facts, q8_0 KV |
| Spark-X2.6-4B-64K-Q8 | `run_spark_x26_4b_64k_q8.sh` | Lowest-memory GGUF |
| Spark MLX oQ4e-fp16 CTX-256K | `run_spark_x26_4b_mlx_ctx256k.sh` | MLX; THINKING=0 for speed |
| Spark MLX oQ4e-fp16 CTX-128K | `run_spark_x26_4b_mlx_ctx128k.sh` | MLX |
| Spark MLX oQ4e-fp16 CTX-64K | `run_spark_x26_4b_mlx_ctx64k.sh` | MLX |

`master.sh` is the menu/launcher (process guard, port bind, load verification).

## Benchmarks

`benchmark_scripts/` — `spark_mlx_diagnostic_sweep.sh` + `spark_matrix_benchmark.py` (Spark matrix), plus `bench_model_128k.sh`, `quick_sweep.sh`, `kv_fa_threads.sh`, `needle_haystack.sh`, `thermal_sustained.sh`, `hardware_safety_check.sh`, `run_quality_benchmarks.sh`, `run_intelligence_benchmarks_lm_eval.sh`, `run_night_benchmarks.sh`. Dataset in `benchmark_scripts/data/`.

## Docs

`docs/quick_reference.md` (quality-first defaults + safety + measured results), `docs/spark_matrix_benchmark.md`, `docs/benchmark_index.md`, `docs/FLUX3_KLEIN_MAC.md`, `docs/findings_template.md`.

## Masking

Hosts appear as `<HOST>` and home paths as `${HOME}`; `127.0.0.1` is kept as-is. No secrets.

## Not included

Model weights (`models/`, 37 GB+), compiled trees (`llama.cpp*`, `sdcpp`), `.venv`/`.git`/`__pycache__`, `benchmark_scripts/{logs,results}`, `tasks/`, and `Spark-MLX-LLM/` (third-party — link upstream: `github.com/XHToken/Spark-MLX-LLM`).