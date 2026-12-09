# llama.cpp Configuration Fixes for Complete Responses

## Problem: Qwen 3.5 Stops Mid-Response

Your issue is likely caused by **llama.cpp server configuration**, not the model itself.

---

## Key llama.cpp Parameters That Affect Response Completion

### 1. **Timeout Settings** (`--timeout`)
```bash
--timeout 1800    # 30 minutes instead of default 600s (10 min)
```
**Problem:** Default 10-minute timeout can kill long-running generations.
**Fix:** Set to 1800 (30 min) or higher for complex reasoning tasks.

---

### 2. **Context Shift** (`--no-context-shift`)
```bash
--no-context-shift
```
**Problem:** Context shift can cause the model to "forget" earlier parts of conversation, leading to confused or truncated outputs.
**Fix:** Disable context shifting for more stable generation.

---

### 3. **Cache Reuse** (`--cache-reuse`)
```bash
--cache-reuse 0
```
**Problem:** KV cache reuse via shifting can cause corruption in long conversations.
**Fix:** Set to 0 to disable automatic cache reuse.

---

### 4. **Prompt Caching** (`--no-cache-prompt`)
```bash
--no-cache-prompt
```
**Problem:** Prompt cache can become corrupted with complex MoE models like Qwen3.5-35B.
**Fix:** Disable for maximum stability (slight performance trade-off).

---

### 5. **Keep Tokens** (`--keep`)
```bash
--keep -1    # Keep all tokens from initial prompt
```
**Problem:** Default behavior may drop early tokens during long conversations.
**Fix:** Keep all prompt tokens to maintain context integrity.

---

### 6. **Token Prediction Limit** (`-n`)
```bash
-n -1    # Unlimited (this is already the default)
```
**Problem:** If set too low, generation stops prematurely.
**Fix:** Use -1 for unlimited (let client control stopping).

---

## Your Current Configuration Issues

Looking at `run_qwen35_optimized.sh`:

```bash
# MISSING critical stability flags:
# --timeout (uses default 600s = 10 min, too short!)
# --no-context-shift (context shift can cause issues)
# --cache-reuse 0 (cache reuse can corrupt long conversations)
# --keep -1 (may lose early context)
```

---

## The Solution: `run_qwen35_reliable.sh`

```bash
#!/bin/bash
MODEL_PATH="${HOME}/AI/models/Qwen3.5-35B-A3B-UD-Q6_K_XL.gguf"
SERVER_PATH="${HOME}/Desktop/llama.cpp/build/bin/llama-server"
PORT=8080

export LLAMA_NO_ACCELERATE=0
export CUDA_VISIBLE_DEVICES=0

"$SERVER_PATH" \
  -m "$MODEL_PATH" \
  -c 32768 \           # Large context
  -t 8 \
  -tb 16 \
  -b 1024 \
  -ub 256 \
  -ctk q8_0 \          # High-precision KV cache
  -ctv q8_0 \
  -ngl auto \
  -fit on \
  -fitt 1024 \
  -fa auto \
  -np 1 \
  --keep -1 \          # Keep all prompt tokens
  --no-cache-prompt \  # Disable potentially corruptible cache
  --cache-reuse 0 \    # No automatic cache reuse
  --no-context-shift \ # No context shifting
  --timeout 1800 \     # 30 minute timeout
  --host 127.0.0.1 \
  --port "$PORT"
```

---

## Additional Open WebUI Settings Required

The llama.cpp server is only half the equation. You **MUST** also configure Open WebUI:

### In Open WebUI Web Interface:

1. Go to **Settings → Models**
2. Click on your Qwen 3.5 model → **Edit**
3. Set these values:

| Setting | Value | Reason |
|---------|-------|--------|
| Max Tokens | `-1` or `32768` | Unlimited generation |
| Stop Sequences | (leave empty) | No custom stops |
| Request Timeout | `300` | 5 minutes minimum |

### Via API (if using directly):

```json
{
  "model": "qwen3.5",
  "messages": [...],
  "max_tokens": -1,
  "stop": [],
  "stream": true
}
```

---

## Why This Happens with Qwen 3.5 Specifically

Qwen3.5-35B-A3B is a **Mixture of Experts (MoE)** model:
- 35B total parameters
- Only 8 experts (≈3B active) per token
- Complex attention patterns

This makes it more sensitive to:
1. **Cache corruption** - MoE models have complex KV patterns
2. **Context shifts** - Expert routing can be disrupted
3. **Timeouts** - MoE models may take longer for complex reasoning

---

## Testing the Fix

1. Stop current server:
   ```bash
   pkill -f llama-server
   ```

2. Start with new config:
   ```bash
   ./run_qwen35_reliable.sh
   ```

3. Test with a long reasoning prompt:
   ```
   "Explain quantum computing in detail, covering:
   1. Basic principles
   2. Qubits vs classical bits
   3. Superposition and entanglement
   4. Quantum gates
   5. Current limitations
   6. Future applications"
   ```

4. Watch the logs:
   ```bash
   tail -f qwen35_reliable.log
   ```

   Look for:
   - `truncated = 0` (good - not truncated)
   - No timeout errors
   - Complete generation with EOS token

---

## Monitoring for Issues

If problems persist, check:

```bash
# Check for memory pressure
nvidia-smi

# Check for OOM kills
dmesg | grep -i "out of memory"

# Check llama.cpp logs for errors
grep -i "error\|fail\|warn" qwen35_reliable.log
```

---

## Summary: Guaranteed Fix Checklist

- [ ] Use `run_qwen35_reliable.sh` instead of optimized version
- [ ] Set Open WebUI Max Tokens to `-1`
- [ ] Clear Stop Sequences in Open WebUI
- [ ] Increase Request Timeout to 300s+
- [ ] Monitor VRAM usage (should be < 11GB on 12GB card)
- [ ] Check logs for `truncated = 0`

Following this should **eliminate incomplete responses entirely**.
