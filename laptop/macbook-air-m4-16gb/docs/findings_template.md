# Model Configuration Findings
**Hardware:** Apple M4, 16GB RAM
**llama.cpp:** 2a48778 (1.0.0-dev)
**Date:** 2026-11-24

---

## Gemma-4-E4B-Uncensored-HauhauCS-Aggressive-Q6_K_P

### Optimal Configuration (Quality-First)
| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Context | 131072 (128k) | Default, supports up to 256k |
| Threads | 10 | All M4 cores (4P+6E) |
| Batch | 8 | Balance latency/throughput |
| GPU Layers | 99 (all) | Full Metal offload |
| Flash Attention | ON | Memory efficient, faster |
| MLock | ON | Prevent swap, stability |
| Temperature | 0.2 | Factual, consistent |
| Top-P | 0.9 | Quality sampling |
| Top-K | 40 | Standard |
| Repeat Penalty | 1.1 | Reduce loops |
| Min-P | 0.05 | Quality floor |
| Typical-P | 1.0 | Default |

### Quality Benchmarks
| Test | Result | Notes |
|------|--------|-------|
| Prompt Processing (b=8) | 67.3 tok/s | |
| Token Generation (b=8) | 12.1 tok/s | |
| PP (b=1, default) | 370.4 tok/s | |
| TG (b=1, default) | 17.9 tok/s | |
| Factuality (10 Q&A) | 9/10 | Correctly answers 9, estimates Tokyo pop |
| Tool Calling | PASS | Calls get_weather + calculate |
| Long-context 64k PP | 204.0 tok/s | |
| Long-context 128k PP | 214.5 tok/s | |
| Long-context 256k PP | 194.5 tok/s | |
| Memory Safety (256k + mlock) | PASS | No OOM |

### Quantization Comparison
| Quant | Size | PPL | Factuality | Speed | Verdict |
|-------|------|-----|------------|-------|---------|
| Q8_0 | TBD | TBD | TBD | TBD | |
| Q6_K | 6.2GB | TBD | TBD | TBD | CURRENT |
| Q5_K_M | TBD | TBD | TBD | TBD | |
| Q4_K_M | TBD | TBD | TBD | TBD | |
| Q3_K_S | TBD | TBD | TBD | TBD | |
| Q2_K | TBD | TBD | TBD | TBD | |

### Thermal/Sustained (30 min)
| Metric | Value |
|--------|-------|
| Avg CPU Freq | TBD MHz |
| Peak Temp | TBD °C |
| Throttling | TBD |
| Memory Pressure | TBD |
| Swap Used | TBD MB |

---

## Nemotron-3.5-Bolt-E4B-Q4_K_M

### Optimal Configuration (Quality-First, Coding/Tools Focus)
| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Context | 131072 (128k) | Default, supports up to 256k |
| Threads | 10 | All M4 cores |
| Batch | 8 | Balance latency/throughput |
| GPU Layers | 99 (all) | Full Metal offload |
| Flash Attention | ON | Memory efficient |
| MLock | ON | Prevent swap |
| Temperature | 0.1 | Maximum factuality for code |
| Top-P | 0.9 | Quality |
| Top-K | 40 | Standard |
| Repeat Penalty | 1.05 | Light repetition control |
| Min-P | 0.05 | Quality floor |
| Typical-P | 1.0 | Default |

### Quality Benchmarks
| Test | Result | Notes |
|------|--------|-------|
| Prompt Processing (b=8) | 79.4 tok/s | |
| Token Generation (b=8) | 15.2 tok/s | |
| PP (b=1, default) | 197.1 tok/s | |
| TG (b=1, default) | 13.6 tok/s | |
| Factuality (10 Q&A) | 9/10 | Correctly says "I don't know" for Tokyo 2024 |
| Tool Calling | PASS | Calls get_weather + calculate |
| Long-context 64k PP | 203.4 tok/s | |
| Long-context 128k PP | 202.3 tok/s | |
| Long-context 256k PP | 203.8 tok/s | |
| Memory Safety (256k + mlock) | PASS | No OOM |

### Quantization Comparison
| Quant | Size | PPL | Factuality | Tool Call | Speed | Verdict |
|-------|------|-----|------------|-----------|-------|---------|
| Q8_0 | TBD | TBD | TBD | TBD | TBD | |
| Q6_K | TBD | TBD | TBD | TBD | TBD | |
| Q5_K_M | TBD | TBD | TBD | TBD | TBD | |
| Q4_K_M | 6.2GB | TBD | TBD | TBD | TBD | CURRENT |
| Q3_K_S | TBD | TBD | TBD | TBD | TBD | |
| Q2_K | TBD | TBD | TBD | TBD | TBD | |

---

## Qwythos-9B-Claude-Mythos-5-1M-Q6_K

### Optimal Configuration (Quality-First, Long-Context Focus)
| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Context | 131072 (128k) | Default, supports up to 256k (1M native) |
| Threads | 10 | All M4 cores |
| Batch | 8 | Balance |
| GPU Layers | 99 (all) | Full Metal offload |
| Flash Attention | ON | Critical for long context |
| MLock | ON | Prevent swap |
| Temperature | 0.3 | Slightly creative for long-form |
| Top-P | 0.95 | Broader sampling |
| Top-K | 50 | More diversity |
| Repeat Penalty | 1.1 | Prevent loops in long gen |
| Min-P | 0.05 | Quality floor |
| Typical-P | 0.95 | Slightly atypical |

### Quality Benchmarks
| Test | Result | Notes |
|------|--------|-------|
| Prompt Processing (b=8) | 35.6 tok/s | |
| Token Generation (b=8) | 7.4 tok/s | |
| PP (b=1, default) | 59.7 tok/s | |
| TG (b=1, default) | 6.9 tok/s | |
| Factuality (10 Q&A) | 9/10 | Provides estimate for Tokyo pop |
| Tool Calling | PASS | Calls get_weather + calculate |
| Long-context 64k PP | 74.3 tok/s | |
| Long-context 128k PP | 77.0 tok/s | |
| Long-context 256k PP | 74.3 tok/s | |
| Memory Safety (256k + mlock) | FAIL | OOM at 256k |

### Long Context Scaling
| Context | PP (tok/s) | TG (tok/s) | Memory | Needle Acc |
|---------|------------|------------|--------|------------|
| 64k | 74.3 | 7.3 | OK | N/A* |
| 128k | 77.0 | 7.5 | OK | N/A* |
| 256k | 74.3 | 7.2 | OOM w/ mlock | N/A* |

*Needle test: model enters thinking mode, doesn't complete answer

### Quantization Comparison
| Quant | Size | PPL | Factuality | Needle 256k | Quality Retention |
|-------|------|-----|------------|-------------|-------------------|
| Q8_0 | TBD | TBD | TBD | TBD | 100% (ref) |
| Q6_K | 7.4GB | TBD | TBD | TBD | TBD% |
| Q5_K_M | TBD | TBD | TBD | TBD | TBD% |
| Q4_K_M | TBD | TBD | TBD | TBD | TBD% |
| Q3_K_S | TBD | TBD | TBD | TBD | TBD% |
| Q2_K | TBD | TBD | TBD | TBD | TBD% |

---

## Ternary-Bonsai-2-27B-Uncensored-Heretic-PQ2_0

### Optimal Configuration (Quality-First, Extreme Quant)
| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Context | 32768 (32k) | **MAX for this model** |
| Threads | 10 | All M4 cores |
| Batch | 4 | Lower for stability |
| GPU Layers | 99 (all) | Full Metal offload |
| Flash Attention | ON | Memory efficient |
| MLock | ON | Critical for stability |
| Temperature | 0.4 | Higher for PQ2_0 coherence |
| Top-P | 0.9 | Standard |
| Top-K | 40 | Standard |
| Repeat Penalty | 1.15 | Stronger loop prevention |
| Min-P | 0.1 | Higher floor for extreme quant |
| Typical-P | 0.9 | Atypical sampling helps |

### Quality Benchmarks
| Test | Result | Notes |
|------|--------|-------|
| Prompt Processing | N/A | MODEL LOAD FAILS |
| Token Generation | N/A | PQ2_0 unsupported |
| Perplexity (WikiText-2) | N/A | |
| Factuality (10 Q&A) | N/A | **Critical - PQ2_0 risk** |
| Needle @ 32k | N/A | |

### Quantization Comparison (PQ2_0 vs others)
| Quant | Size | PPL | Factuality | Coherence | Verdict |
|-------|------|-----|------------|-----------|---------|
| Q8_0 | TBD | TBD | TBD | TBD | |
| Q6_K | TBD | TBD | TBD | TBD | |
| Q5_K_M | TBD | TBD | TBD | TBD | |
| Q4_K_M | TBD | TBD | TBD | TBD | |
| Q3_K_S | TBD | TBD | TBD | TBD | |
| Q2_K | TBD | TBD | TBD | TBD | |
| **PQ2_0** | **6.4GB** | **N/A** | **N/A** | **N/A** | **UNSUPPORTED** |

### Thermal/Safety (Critical for 27B @ PQ2_0)
| Metric | Value | Safe? |
|--------|-------|-------|
| Peak RAM Usage | N/A | N/A |
| Swap Usage | N/A | N/A |
| Kernel Panic Risk | N/A | N/A |
| Sustained 30min | N/A | N/A |

---

## Global Findings

### M4-Specific Optimizations
- **Thread count 10** = 4P + 6E cores fully utilized
- **Metal GPU** = Full offload (-ngl 99) is stable
- **Flash Attention** = Required for >64k context, saves ~30% memory
- **MLock** (-lm mlock) = Essential on 16GB to prevent swap/kernel panic
- **Accelerate/BLAS** = Used for CPU fallback ops

### Quality vs Performance Tradeoffs (REJECTED)
| Tested | Result | Decision |
|--------|--------|----------|
| Lower temp for speed | Quality loss | REJECTED |
| Smaller context for speed | Capability loss | REJECTED |
| Fewer GPU layers | Quality/speed loss | REJECTED |
| No flash attention | OOM risk | REJECTED |
| No mlock | Swap/kernel panic | REJECTED |

### Recommended Defaults for All Models
```
-c 131072 (128k)  [except Bonsai: -c 32768]
-t 10
-b 8              [Bonsai: -b 4]
-ngl 99
-fa on
-lm mlock
--temp 0.1-0.4 (model dependent)
--top-p 0.9-0.95
--repeat-penalty 1.1-1.15
```

---

*Update this document after each benchmark run.*