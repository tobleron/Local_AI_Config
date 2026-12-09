# Qwen3.5-35B-A3B Maximum Context Size Guide

## Model Native Capacity
```
Native Context: 262,144 tokens (256K)
Architecture:   Qwen3.5 MoE (35B total, 8 experts active)
Quantization:   Q6_K_XL (29.86 GB file size)
```

---

## Your Hardware Analysis
```
GPU: NVIDIA RTX 3060 12GB
RAM: 62 GB system memory
CPU: 16 threads
```

---

## Maximum Context Configurations

### Configuration 1: BALANCED (Recommended for Daily Use)
```bash
Context: 32,768 (32K)
Speed:   ~25-30 tokens/sec
VRAM:    ~10.5 GB (fits entirely in GPU)
RAM:     Minimal usage
```

**Best for:**
- Normal conversations
- Document Q&A (up to ~50 pages)
- Code completion
- Quick reasoning tasks

**Script:** `run_qwen35_reliable.sh`

---

### Configuration 2: EXTENDED (Good for Long Documents)
```bash
Context: 65,536 (64K)
Speed:   ~15-20 tokens/sec
VRAM:    ~10 GB (model + partial KV)
RAM:     ~15-20 GB (KV cache overflow)
```

**Best for:**
- Long document analysis (~100-150 pages)
- Multi-document comparisons
- Extended conversations (50+ messages)
- Book chapter analysis

**Config:**
```bash
-c 65536 \
-ctk q8_0 \
-ctv q8_0 \
-ngl auto \
-fit on \
-fitt 512
```

---

### Configuration 3: MAXIMUM (Your Question!)
```bash
Context: 131,072 (128K)
Speed:   ~8-12 tokens/sec
VRAM:    ~10 GB (model layers offloaded strategically)
RAM:     ~35-40 GB (heavy KV cache in system RAM)
```

**Best for:**
- Full book analysis (~300-400 pages)
- Complete codebase understanding
- Very long conversations (200+ messages)
- Legal/technical document suites
- Research paper collections

**Script:** `run_qwen35_max_context.sh`

---

### Configuration 4: ABSOLUTE MAXIMUM (Theoretical)
```bash
Context: 262,144 (256K - native limit)
Speed:   ~4-6 tokens/sec
VRAM:    ~8-9 GB
RAM:     ~55-60 GB (near system limit)
```

**⚠️ WARNINGS:**
- Very slow generation
- Risk of OOM if system uses RAM for other tasks
- May be unstable for long sessions
- Only use when you truly need 256K

**Config:**
```bash
-c 262144 \
-ctk q4_0 \
-ctv q4_0 \
-ngl 99 \
-b 128 \
-ub 64 \
--no-mmap
```

---

## Memory Calculation Formula

```
KV Cache Memory per Token:
- K cache: 2 heads × 256 dim × 2 bytes (f16) = 1,024 bytes
- V cache: 2 heads × 256 dim × 2 bytes (f16) = 1,024 bytes
- Total per token: 2,048 bytes (f16)

With q8_0 quantization:
- Total per token: ~512 bytes

With q4_0 quantization:
- Total per token: ~256 bytes
```

**Example: 128K context with q4_0 KV cache**
```
131,072 tokens × 256 bytes = 32 MB (pure KV data)
+ overhead (checkpoints, buffers) = ~100-200 MB
+ model weights = ~30 GB
+ compute buffers = ~2-3 GB
= Total: ~32-36 GB RAM usage
```

---

## Thinking Mode Impact

### With Thinking Mode ENABLED (default)
```
- Thinking tokens consume 2-3x more context
- A 1000 token answer might use 3000 context
- Effective usable context: ~33% of setting
```

### With Thinking Mode DISABLED
```bash
# In Open WebUI model settings:
"add_thinking_tokens": false

# Or via API:
{
  "extra_body": {
    "thinking": false
  }
}
```
```
- Direct answers only
- Full context available for actual content
- Effective usable context: 100% of setting
```

---

## Optimizations for Maximum Context

### 1. KV Cache Quantization
| Type | Memory/Token | Quality | Recommendation |
|------|--------------|---------|----------------|
| f16  | 2,048 bytes  | Best    | Only for <16K context |
| q8_0 | 512 bytes    | Great   | Best balance (16K-64K) |
| q4_0 | 256 bytes    | Good    | Max context (64K+) |

### 2. Batch Size Reduction
```bash
# Smaller batches = less memory pressure
-b 256 -ub 128   # For 64K+ context
-b 512 -ub 256   # For 32K context
-b 1024 -ub 512  # For <16K context (faster)
```

### 3. Memory Mapping
```bash
--no-mmap    # Better for very large contexts (>64K)
             # Uses more RAM but more stable

--mmap       # Default, better for smaller contexts
             # Uses less RAM but may be slower
```

### 4. GPU Layer Offloading
```bash
-ngl 99      # Maximize GPU layers (faster but less context)
-ngl auto    # Let llama.cpp decide (balanced)
-ngl 40      # Fewer GPU layers, more RAM for context
```

---

## Recommended Configurations by Use Case

### Daily Chat / Quick Questions
```bash
Context: 8,192
Speed:   ~30+ tok/s
Config:  run_qwen35_reliable.sh (modify -c 8192)
```

### Document Analysis (50-100 pages)
```bash
Context: 32,768
Speed:   ~25 tok/s
Config:  run_qwen35_reliable.sh
```

### Book Analysis (200-400 pages)
```bash
Context: 65,536 - 131,072
Speed:   ~10-15 tok/s
Config:  run_qwen35_max_context.sh
```

### Complete Codebase / Full Book
```bash
Context: 131,072 - 262,144
Speed:   ~5-8 tok/s
Config:  Custom 256K config (see above)
```

---

## Testing Your Maximum Context

```bash
# 1. Start with balanced config
./run_qwen35_reliable.sh

# 2. Monitor memory usage
watch -n1 'free -h && echo "---" && nvidia-smi --query-gpu=memory.used,memory.total --format=csv'

# 3. Test with long prompt
# (Paste a 50K token document and ask for summary)

# 4. If stable, try max context config
./run_qwen35_max_context.sh

# 5. Monitor for OOM or instability
tail -f reliable_start.log | grep -i "error\|warn\|oom"
```

---

## Summary: Your Maximum Context

| Config | Context | Speed | Stability | Use Case |
|--------|---------|-------|-----------|----------|
| Balanced | 32K | ~25 tok/s | ★★★★★ | Daily use |
| Extended | 64K | ~15 tok/s | ★★★★☆ | Long docs |
| Maximum | 128K | ~10 tok/s | ★★★☆☆ | Books |
| Absolute | 256K | ~5 tok/s | ★★☆☆☆ | Extreme cases |

**Recommended Maximum for Daily Use: 64K-128K**

With thinking mode disabled and q4_0 KV cache, you can reliably use **128K context** with good stability.
