#!/bin/bash
set -euo pipefail

# Spark-X2.6-4B Abliterated Uncensored MLX oQ4e-fp16 — CTX 256K
# Engine: XHToken/Spark-MLX-LLM native-MLX fallback (spark-mlx-ext unavailable without Xcode Metal)
# Weights shared via symlink; variant config sets max_position_embeddings=262144.
# Full-attention KV is capped with RotatingKVCache(max_size=262144); sliding layers stay 512.
# NOTE: this caps KV retention; it is not a hard request-length reject.
# Benchmarks + findings: docs/spark_matrix_benchmark.md

ROOT="${HOME}/Local_AI"
ENGINE="$ROOT/Spark-MLX-LLM"
MODEL="$ROOT/models/Spark-X2.6-4B-Abliterated-Uncensored-MLX-oQ4e-fp16-CTX-256K"
MODEL_NAME="${MODEL_NAME:-Spark-X2.6-4B-Abliterated-Uncensored-MLX-oQ4e-fp16-CTX-256K}"
# Advertise a relative, config-safe model ID via /v1/models. The absolute path
# starts with "/" which picoclaw rejects in model_list; the relative form
# resolves to the same weights from ROOT and is accepted by the server.
MODEL_ARG="models/$(basename "$MODEL")"
cd "$ROOT"

HOST=127.0.0.1
PORT="${PORT:-8080}"
CONTEXT=262144

TEMP="${TEMP:-0.0}"
TOP_P="${TOP_P:-1.0}"
TOP_K="${TOP_K:-0}"
MIN_P="${MIN_P:-0.0}"
# thinking high can consume thousands of tokens before the answer; 4096 caused
# Hermes finish_reason=length. Override with MAX_TOKENS=... if needed.
MAX_TOKENS="${MAX_TOKENS:-4096}"
PREFILL_STEP_SIZE="${PREFILL_STEP_SIZE:-256}"
PROMPT_CACHE_SIZE="${PROMPT_CACHE_SIZE:-1}"
# Bound the KV cache so agent prompts with many tool definitions cannot exhaust
# Metal unified memory (the 256K default context otherwise OOMs on a 16GB M4).
PROMPT_CACHE_BYTES="${PROMPT_CACHE_BYTES:-2147483648}"
# Quality-first default (model chat_template: enable_thinking=true, high).
# Benchmark: thinking ON  -> 10/10 factuality, 4/4 reasoning, 3/3 stable.
#            thinking OFF -> 10/10 factuality, 2/4 reasoning, 3/3 stable.
# Set THINKING=0 for maximum speed / agentic short answers.
# Benchmark 2026-12-04 (spark_mlx_sweep_20261204_160838 + 184927): thinking ON
# never exited the thinking channel for long generations (token budget consumed,
# no content, reasoning 12-gram repeat growing with budget); thinking OFF produced
# clean long content (repeat=1, ok=100%). Disable thinking for long generations.
if [[ "${THINKING:-0}" == "1" && "$MAX_TOKENS" -gt 4096 ]]; then
    THINKING=0
fi
REASONING_EFFORT="${REASONING_EFFORT:-high}"

if [[ ! -f "$MODEL/model.safetensors" ]]; then
    echo "Missing model weights: $MODEL/model.safetensors" >&2
    exit 1
fi
if [[ ! -x "$ENGINE/.venv/bin/spark-mlx-server" ]]; then
    echo "Missing spark-mlx-server: $ENGINE/.venv/bin/spark-mlx-server" >&2
    exit 1
fi

echo "[$(date '+%H:%M:%S')] Starting $MODEL_NAME at http://$HOST:$PORT"
echo "Context cap: $CONTEXT | KV: MLX model precision, full-attn rotating + sliding-512 | Max output: $MAX_TOKENS"
echo "Prefill step: $PREFILL_STEP_SIZE | Prompt cache size: $PROMPT_CACHE_SIZE${PROMPT_CACHE_BYTES:+ | Prompt cache bytes: $PROMPT_CACHE_BYTES}"

args=(
    --model "$MODEL_ARG"
    --host "$HOST"
    --port "$PORT"
    --temp "$TEMP"
    --top-p "$TOP_P"
    --top-k "$TOP_K"
    --min-p "$MIN_P"
    --max-tokens "$MAX_TOKENS"
    --prefill-step-size "$PREFILL_STEP_SIZE"
    --prompt-cache-size "$PROMPT_CACHE_SIZE"
)
if [[ "$THINKING" == "1" ]]; then
    args+=(--thinking --reasoning-effort "$REASONING_EFFORT")
else
    args+=(--no-thinking)
fi
if [[ -n "${PROMPT_CACHE_BYTES:-}" ]]; then
    args+=(--prompt-cache-bytes "$PROMPT_CACHE_BYTES")
fi

exec "$ENGINE/.venv/bin/spark-mlx-server" "${args[@]}" "$@"
