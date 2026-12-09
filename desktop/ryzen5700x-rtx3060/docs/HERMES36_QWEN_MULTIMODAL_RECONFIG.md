# Hermes 3.6 Qwen Multimodal (Vision) - Reconfiguration Guide

> **Purpose:** Step-by-step instructions to reconfigure/redeploy the Hermes 3.6-35B-A3B model with multimodal (vision) support for OpenWebUI. Everything here reflects the current working setup.

> **Last verified:** 2026-10-22  
> **Hardware:** NVIDIA RTX 3060 12GB (Ampere, sm_86), AMD Ryzen 7 5700X, 64GB RAM  
> **Model:** Hermes3.6-35B-A3B-Uncensored-Genesis-APEX-Compact (Qwen3.6-based MoE hybrid)  
> **Status:** Working multimodal with OpenWebUI ✓

---

## 1. Quick Reference - Current Working Configuration

| Component | Path/Value | Notes |
|-----------|-------------|-------|
| **Run Script** | `${HOME}/llama/scripts/run_hermes3.6-35b_a3b_128k.sh` | Orchestrator menu option 6 |
| **GGUF Model** | `${HOME}/llama/models/Hermes3.6-35B-A3B-Uncensored-Genesis-APEX-Compact.gguf` | 16.23 GiB, Q4_K_M mixed imatrix |
| **Multimodal Projector (mmproj)** | `${HOME}/llama/models/mmproj-Hermes3.6-35B-A3B-Uncensored-Genesis-F16.gguf` | F16, ~899MB, runs on CPU |
| **llama-server Binary** | `${HOME}/Local_AI/llama.cpp/build/bin/llama-server` | Custom CUDA build for Ampere (ARCHS=860) |
| **Log File** | `${HOME}/llama/logs/hermes36.log` | For debugging |
| **OpenWebUI** | Running on port 8082 | Connects to llama-server on 8080 via OpenAI API |
| **llama-server** | Running on port 8080 | OpenAI-compatible API endpoint |

---

## 2. Prerequisites

Before reconfiguring, ensure you have:

- [ ] The GGUF model file in place
- [ ] The mmproj file for vision (same model family)
- [ ] Custom llama.cpp build at `${HOME}/Local_AI/llama.cpp/build/bin/llama-server` with CUDA support
- [ ] OpenWebUI installed
- [ ] Orchestrator script at `${HOME}/llama/orchestrator.sh`

---

## 3. Multimodal (Vision) Configuration Details

### Why vision is configured this way

The script has specific vision settings for stability on 12GB VRAM:

```bash
MMPROJ_ARGS=(--mmproj "$MMPROJ_PATH" --no-mmproj-offload --image-min-tokens 1024)
```

- **`--mmproj`**: Points to the F16 vision projector
- **`--no-mmproj-offload`**: Projector stays on CPU. The F16 projector is ~899MB; with only ~450MB VRAM headroom above fit target, GPU offload risks startup abort
- **`--image-min-tokens 1024`**: **CRITICAL** for Qwen-VL. Fewer tokens break OCR/grounding accuracy (200 tokens misread text, 1024 tokens reads correctly)

### Toggling Vision

To **disable** vision: `export MMPROJ_PATH=""` before running the script  
To **enable** vision: Set `MMPROJ_PATH` to the mmproj file (default is set in script)

---

## 4. Step-by-Step Reconfiguration

### Option A: Using the Orchestrator (Recommended)

1. Start the orchestrator:
   ```bash
   cd ${HOME}/llama
   ./orchestrator.sh
   ```

2. Select option **6** for "Hermes 3.6 35b A3b 128k" (or the corresponding menu entry)
3. The orchestrator will:
   - Kill any running model server
   - Start the web UI and any helper services if not running
   - Launch the Hermes script in background
4. Wait ~10-15 seconds and check status with option `S`

### Option B: Manual Restart

If you need more control or the orchestrator has issues:

```bash
# Find and kill existing llama-server
PID=$(pgrep -f 'llama-server-cuda' | head -1)
if [ -n "$PID" ]; then
  kill $PID
  sleep 6
fi

# Start Hermes with logging
cd ${HOME}/llama
setsid nohup bash scripts/run_hermes3.6-35b_a3b_128k.sh \
  > logs/hermes36.log 2>&1 < /dev/null &
disown

# Wait and check
sleep 15
tail -30 logs/hermes36.log
```

**⚠️ WARNING:** Never use `pkill -f llama-server-cuda` as it may match your own command and kill your session. Always use PID-based killing.

---

## 5. Verifying the Setup

### Check startup logs (must see these)

```bash
tail -40 ${HOME}/llama/logs/hermes36.log
```

Look for:
```
will leave <N> >= 1536 MiB of free device memory, no changes needed
llama_context: n_ctx         = 131072
llama_kv_cache:      CUDA0 KV buffer size =  2560.00 MiB
```

If `will leave` line is missing → server aborted due to VRAM fit failure (see troubleshooting).

### Check running processes and ports

```bash
# Check model server
pgrep -fa "llama-server.*8080"

# Check OpenWebUI
pgrep -fa "webui.*serve"

# Check health endpoints
curl -s -o /dev/null -w 'llama:8080=%{http_code}\n' http://127.0.0.1:8080/health
curl -s -o /dev/null -w 'webui:8082=%{http_code}\n' http://127.0.0.1:8082/health
```

### Check VRAM usage

```bash
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv
```

Expected: ~9.4-9.9GB used out of 11.9GB usable.

### Test multimodal capability

1. Open OpenWebUI at `http://localhost:8082` (or your IP)
2. Select the Hermes model
3. Upload an image and ask a question about it
4. Should work correctly with OCR/description tasks

### Test API directly

```bash
curl -s -X POST http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Hermes3.6-35B-A3B-Uncensored-Genesis-APEX-Compact.gguf","messages":[{"role":"user","content":"Hello, are you working?"}],"max_tokens":50}' \
  | python3 -m json.tool | head -30
```

---

## 6. Key Configuration Parameters (Current)

These are in `run_hermes3.6-35b_a3b_128k.sh`. Only change one at a time and test.

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| `CTX_SIZE` | 131072 (128K) | Sweet spot on 12GB. 256K needs too much KV cache even with q4_0 |
| `KV_CACHE_TYPE` | f16 (-ctk/-ctv) | Better attention fidelity than q4_0, critical for long context/extraction |
| `GPU_LAYERS` | all (-ngl) | All layers on GPU |
| `N_CPU_MOE` | 27 (--n-cpu-moe) | Optimized balance - 5 MoE layers on GPU. Going to 26 saves little margin |
| `BATCH_SIZE`/`UBATCH_SIZE` | 2048/512 | Fast prompt ingestion |
| `FIT_TARGET` | 1536 (-fitt) | Safety margin - server aborts if can't maintain this |
| `REASONING` | off (--reasoning off) | Direct responses, no thinking delay |
| `TEMP/TOP-K/TOP-P/MIN-P` | 0.6/20/1.0/0.0 | Precise extraction preset, top-p/min-p disabled per SVD guidance |
| `MAX_TOKENS` | 16384 (--n-predict) | Reply cap when not specified by request |

---

## 7. OpenWebUI Integration Notes

### Important: Patch Status

A small local patch to the web UI only matches models containing `'qwen3.6'` in the name. **Hermes3.6 contains "3.6" but not "qwen3.6"** so it is NOT affected by this patch.

This is actually **good** for our current setup:
- No token cap forced to 8192 (we get full 16384)
- Continue button works fine with thinking OFF
- No message manipulation

### If thinking is ever enabled

If you switch to `--reasoning on` in the future:
1. The OpenWebUI patch MUST be generalized to also match `hermes3.6`
2. Otherwise "Continue" button will return HTTP 400 due to assistant-message prefill incompatibility
3. See `docs/HERMES36_GENESIS_CONFIG_GUIDE.md` section 13 for details

### WebUI Parameters

OpenWebUI does **not** override model sampling parameters by default (all fields null in DB). Server defaults apply. You can leave "Max Response Length" empty in Advanced Parameters to use the 16384 cap.

---

## 8. Troubleshooting

### Server won't start - "tensor_buft_overrides already set by user, abort"

This means `--fit` can't achieve the target. Causes:
- Not enough VRAM free at startup (other GPU processes running)
- Too many MoE layers moved to GPU (n-cpu-moe too low)
- Context too large

**Fix:**
1. Close GPU-heavy apps (games, other AI tools)
2. Check `nvidia-smi` for other processes
3. Try increasing `N_CPU_MOE` (move more to CPU, e.g., 28-32)
4. Ensure `FIT_TARGET=1536` is maintained

### Vision not working / errors about mmproj

1. Verify mmproj exists: `ls -lh ${HOME}/llama/models/mmproj-Hermes3.6-35B-A3B-Uncensored-Genesis-F16.gguf`
2. Check it's loaded in logs: look for "mmproj" in startup output
3. Ensure using `--no-mmproj-offload` (as configured) - GPU offload often fails on this setup
4. Try increasing swap or closing other apps if OOM

### Slow in OpenWebUI but fast on API

This is expected due to hybrid architecture (30 SSM + 10 attention layers). llama.cpp cannot cache partial prefixes for hybrid models, so every turn reprocesses full history. See `HERMES36_GENESIS_CONFIG_GUIDE.md` section 10.

**Mitigations:**
- Start fresh chats when switching topics/documents
- Keep `CACHE_RAM=2048` (higher values don't help)
- Be aware WebUI often sends larger histories than direct API calls

### Model not appearing in orchestrator menu

The orchestrator finds scripts matching `run_*.sh` in `SCRIPTS_DIR` (`${HOME}/AI/scripts/`). The Hermes script is named `run_hermes3.6-35b_a3b_128k.sh` so it should appear. Check:
```bash
ls ${HOME}/AI/scripts/run_hermes*
```

---

## 9. Files to Preserve/Backup

When making changes, keep these backups:

| File | Purpose |
|------|---------|
| `scripts/run_hermes3.6-35b_a3b_128k.sh.bak-*` | Existing backups (stage1, ncmoe32, pre-mmproj etc.) |
| `logs/hermes36*.log` | Performance baselines for comparison |
| This guide + `HERMES36_GENESIS_CONFIG_GUIDE.md` | Documentation |

---

## 10. Quick Reconfiguration Checklist

- [ ] Verify model and mmproj files exist at correct paths
- [ ] Check VRAM is free (no other heavy GPU processes)
- [ ] Review script for any needed env var overrides
- [ ] Start via orchestrator or manual method
- [ ] Check logs for successful startup with correct settings
- [ ] Verify health endpoints respond
- [ ] Test text generation
- [ ] Test vision/multimodal with an image
- [ ] Test in OpenWebUI
- [ ] Update this doc if you change anything

---

**For deep technical details, see:** [`HERMES36_GENESIS_CONFIG_GUIDE.md`](./HERMES36_GENESIS_CONFIG_GUIDE.md) - Contains full benchmarking, VRAM calculations, sampling rationale, and change history.  
**For OpenWebUI patch details:** [`OPENCODE_CONFIG.md`](./OPENCODE_CONFIG.md) or the patch script itself.
