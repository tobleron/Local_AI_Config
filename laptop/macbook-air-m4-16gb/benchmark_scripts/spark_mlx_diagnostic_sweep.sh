#!/usr/bin/env bash
# Spark-X2.6-4B MLX diagnostic sweep.
#
# Purpose: find the MLX configuration that stops repetition loops and keeps
# long-context quality, without touching the GGUF profiles (which already work).
#
# The sweep is split into independent server launches. Sampling profiles are
# sent per request, so one launch can A/B all of them. Thinking on/off is also
# sent per request (chat_template_kwargs), with the server default as fallback.
#
# Modes:
#   probe    ~20-40m : 64K longform only, thinking on, all sampling profiles
#   quick    ~25-35m : 64K, 4 sampling profiles on short tests, longform on
#                      greedy/spark, thinking on/off
#   standard ~45-75m : quick matrix + factual/multiturn/needle, prefill and
#                      prompt-cache variants, 256K tier
#   full     ~2-3 h  : standard + 128K tier, 64K needle on 128K, stock-cache A/B
#
# Nothing is tuned automatically. Results are written to
# benchmark_scripts/results/spark_mlx_sweep_<timestamp>/ and summarized there.
#
# Usage:
#   ./benchmark_scripts/spark_mlx_diagnostic_sweep.sh                # standard
#   ./benchmark_scripts/spark_mlx_diagnostic_sweep.sh --mode probe
#   ./benchmark_scripts/spark_mlx_diagnostic_sweep.sh --mode quick
#   ./benchmark_scripts/spark_mlx_diagnostic_sweep.sh --mode full --focus gguf
#   ./benchmark_scripts/spark_mlx_diagnostic_sweep.sh --stop-existing
#   ./benchmark_scripts/spark_mlx_diagnostic_sweep.sh --mode quick \
#       --tests longform --profiles greedy,spark,gguf,antiloop
#
# The script refuses to run if the port is busy, swap is high, or free memory
# is low. Override with --stop-existing / --allow-swap deliberately.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENGINE="$ROOT/Spark-MLX-LLM"
SERVER_BIN="$ENGINE/.venv/bin/spark-mlx-server"
PYTHON="$ENGINE/.venv/bin/python"
MODELS="$ROOT/models"

HOST="127.0.0.1"
PORT="${PORT:-8080}"
MODE="standard"
FOCUS_PROFILE="${FOCUS_PROFILE:-spark}"
STOP_EXISTING=0
ALLOW_SWAP=0
MAX_OUTPUT="${MAX_OUTPUT:-16384}"
REQUEST_TIMEOUT="${REQUEST_TIMEOUT:-1800}"
MAX_SWAP_MB="${MAX_SWAP_MB:-1024}"
MIN_FREE_PCT="${MIN_FREE_PCT:-10}"
CUSTOM_TESTS="${CUSTOM_TESTS:-}"
CUSTOM_PROFILES="${CUSTOM_PROFILES:-}"
SWEEP_MAX_SWAP_MB="${SWEEP_MAX_SWAP_MB:-4096}"
SWEEP_MAX_RSS_MB="${SWEEP_MAX_RSS_MB:-12000}"

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="$ROOT/benchmark_scripts/results/spark_mlx_sweep_$STAMP"
RUNS="$OUT/runs"
RAWS="$OUT/raw"
LOGS="$OUT/logs"
SERVER_PID=""
SERVER_HELP=""

usage() {
    sed -n '2,27p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit 0
}

while (($#)); do
    case "$1" in
        --mode) MODE="${2:?}"; shift 2 ;;
        --focus) FOCUS_PROFILE="${2:?}"; shift 2 ;;
        --port) PORT="${2:?}"; shift 2 ;;
        --max-output) MAX_OUTPUT="${2:?}"; shift 2 ;;
        --timeout) REQUEST_TIMEOUT="${2:?}"; shift 2 ;;
        --stop-existing) STOP_EXISTING=1; shift ;;
        --allow-swap) ALLOW_SWAP=1; shift ;;
        --tests) CUSTOM_TESTS="${2:?}"; shift 2 ;;
        --profiles) CUSTOM_PROFILES="${2:?}"; shift 2 ;;
        -h|--help) usage ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

case "$MODE" in probe|quick|standard|full) ;; *) echo "--mode must be probe|quick|standard|full" >&2; exit 2 ;; esac
case "$FOCUS_PROFILE" in greedy|spark|gguf|antiloop|antiloop2) ;; *) echo "Unknown focus profile: $FOCUS_PROFILE" >&2; exit 2 ;; esac
[[ "$PORT" =~ ^[0-9]+$ ]] && (( PORT >= 1 && PORT <= 65535 )) \
    || { echo "--port must be 1-65535" >&2; exit 2; }
[[ "$MAX_OUTPUT" =~ ^[0-9]+$ ]] && (( MAX_OUTPUT >= 1 )) \
    || { echo "--max-output must be a positive integer" >&2; exit 2; }
[[ "$REQUEST_TIMEOUT" =~ ^[0-9]+$ ]] && (( REQUEST_TIMEOUT >= 1 )) \
    || { echo "--timeout must be a positive integer" >&2; exit 2; }
if [[ -n "$CUSTOM_TESTS" ]]; then
    ok_tests="count longform reason factual toolcall multiturn needle8k needle32k needle64k stability"
    for t in ${CUSTOM_TESTS//,/ }; do
        if [[ " $ok_tests " != *" $t "* ]]; then
            echo "--tests unknown test: $t" >&2; exit 2; fi
    done
fi
if [[ -n "$CUSTOM_PROFILES" ]]; then
    ok_profiles="greedy spark gguf antiloop antiloop2"
    for p in ${CUSTOM_PROFILES//,/ }; do
        if [[ " $ok_profiles " != *" $p "* ]]; then
            echo "--profiles unknown profile: $p" >&2; exit 2; fi
    done
fi
if [[ "$ALLOW_SWAP" -eq 1 ]]; then
    # The flag deliberately accepts a high-swap start, so do not abort mid-run
    # on the same condition.
    SWEEP_MAX_SWAP_MB=999999
fi
export SWEEP_MAX_SWAP_MB SWEEP_MAX_RSS_MB

mkdir -p "$RUNS" "$RAWS" "$LOGS"

log() {
    printf '[%s] %s\n' "$(date '+%H:%M:%S')" "$*" | tee -a "$OUT/driver.log"
}

die() {
    log "ERROR: $*"
    exit 1
}

cleanup() {
    if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
        kill -TERM "$SERVER_PID" 2>/dev/null || true
        for _ in {1..20}; do
            kill -0 "$SERVER_PID" 2>/dev/null || break
            sleep 0.5
        done
        kill -9 "$SERVER_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'cleanup; exit 130' INT TERM

collect_environment() {
    {
        echo "# Spark MLX diagnostic sweep environment"
        echo "date: $(date -Iseconds)"
        echo "mode: $MODE focus: $FOCUS_PROFILE port: $PORT"
        echo "max_output: $MAX_OUTPUT timeout: $REQUEST_TIMEOUT max_swap_mb: $MAX_SWAP_MB min_free_pct: $MIN_FREE_PCT"
        echo
        sw_vers 2>/dev/null || true
        uname -a
        echo
        sysctl -n hw.memsize 2>/dev/null | awk '{printf "hw.memsize: %s (%.1f GiB)\n", $1, $1/1073741824}'
        sysctl -n vm.swapusage 2>/dev/null || true
        memory_pressure 2>/dev/null | tail -3 || true
        pmset -g therm 2>/dev/null || true
        echo
        echo "## engine git status"
        git -C "$ENGINE" status --short 2>/dev/null || true
        echo
        echo "## engine diff"
        git -C "$ENGINE" diff 2>/dev/null || true
        echo
        echo "## server help"
        "$SERVER_BIN" --help 2>&1 || true
        echo
        echo "## model configs"
        for d in "$MODELS"/Spark-X2.6-4B-Abliterated-Uncensored-MLX-oQ4e-fp16-CTX-*; do
            [[ -d "$d" ]] || continue
            echo "### $d"
            "$PYTHON" -c 'import json,sys; c=json.load(open(sys.argv[1])); print({k:c.get(k) for k in ("max_position_embeddings","sliding_window","torch_dtype","tie_word_embeddings")})' "$d/config.json" 2>/dev/null || true
        done
    } > "$OUT/environment.txt" 2>&1
}

port_pids() {
    lsof -nP -iTCP:"$PORT" -sTCP:LISTEN -t 2>/dev/null || true
}

preflight() {
    [[ -x "$SERVER_BIN" ]] || die "missing $SERVER_BIN"
    [[ -x "$PYTHON" ]] || die "missing $PYTHON"
    local ctxs=(64K)
    if [[ "$MODE" == "standard" || "$MODE" == "full" ]]; then
        ctxs+=(256K)
    fi
    if [[ "$MODE" == "full" ]]; then
        ctxs+=(128K)
    fi
    local ctx
    for ctx in "${ctxs[@]}"; do
        [[ -f "$MODELS/Spark-X2.6-4B-Abliterated-Uncensored-MLX-oQ4e-fp16-CTX-$ctx/model.safetensors" ]] \
            || die "missing CTX-$ctx weights"
    done

    SERVER_HELP="$("$SERVER_BIN" --help 2>&1 || true)"

    local pids
    pids="$(port_pids)"
    if [[ -n "$pids" ]]; then
        if [[ "$STOP_EXISTING" -ne 1 ]]; then
            die "port $PORT is busy (pids: $pids). Re-run with --stop-existing to stop spark-mlx-server only."
        fi
        local pid cmd
        for pid in $pids; do
            cmd="$(ps -o command= -p "$pid" 2>/dev/null || true)"
            case "$cmd" in
                *spark-mlx-server*|*stock_cache_server.py*|*llama-server*)
                    log "stopping existing server pid $pid"
                    kill -TERM "$pid" 2>/dev/null || true
                    ;;
                *)
                    die "port $PORT held by non-model process pid $pid: $cmd"
                    ;;
            esac
        done
        for _ in {1..20}; do
            [[ -z "$(port_pids)" ]] && break
            sleep 0.5
        done
        [[ -z "$(port_pids)" ]] || die "port $PORT still busy after stop"
    fi

    local swap_line swap_used
    swap_line="$(sysctl -n vm.swapusage 2>/dev/null || true)"
    swap_used="$(sed -E 's/.*used = ([0-9.]+)M.*/\1/' <<<"$swap_line")"
    [[ "$swap_used" =~ ^[0-9.]+$ ]] || swap_used=0
    if awk -v u="$swap_used" -v m="$MAX_SWAP_MB" 'BEGIN{exit !(u>m)}'; then
        if [[ "$ALLOW_SWAP" -ne 1 ]]; then
            die "swap in use ${swap_used}MB > ${MAX_SWAP_MB}MB; reboot/close apps or pass --allow-swap"
        fi
        log "WARNING: high swap ${swap_used}MB (continuing due to --allow-swap)"
    fi

    local free_pct
    free_pct="$(memory_pressure 2>/dev/null | awk -F': ' '/System-wide memory free percentage/ {gsub(/%/,"",$2); print $2}' | tail -1)"
    if [[ "$free_pct" =~ ^[0-9]+$ ]] && (( free_pct < MIN_FREE_PCT )); then
        die "free memory ${free_pct}% < ${MIN_FREE_PCT}%; close apps before running"
    fi

    log "preflight ok: mode=$MODE focus=$FOCUS_PROFILE swap=${swap_used}MB free=${free_pct:-?}%"
}

has_flag() {
    grep -q -- "$1" <<<"$SERVER_HELP"
}

model_for_ctx() {
    case "$1" in
        64) echo "$MODELS/Spark-X2.6-4B-Abliterated-Uncensored-MLX-oQ4e-fp16-CTX-64K" ;;
        128) echo "$MODELS/Spark-X2.6-4B-Abliterated-Uncensored-MLX-oQ4e-fp16-CTX-128K" ;;
        256) echo "$MODELS/Spark-X2.6-4B-Abliterated-Uncensored-MLX-oQ4e-fp16-CTX-256K" ;;
        *) return 1 ;;
    esac
}

write_stock_cache_wrapper() {
    cat > "$OUT/stock_cache_server.py" <<'PYWRAP'
# Reproduce the pre-patch cache layout: sliding layers rotate at 512,
# full-attention layers use an unbounded KVCache.
import sys
from mlx_lm.models.cache import KVCache, RotatingKVCache
from spark_mlx_llm.model import Model


def _stock_make_cache(self):
    return [
        RotatingKVCache(max_size=self.args.sliding_window, keep=0)
        if layer.is_sliding
        else KVCache()
        for layer in self.layers
    ]


Model.make_cache = _stock_make_cache
from spark_mlx_llm.commands.server import main

sys.exit(main() or 0)
PYWRAP
}

stop_server() {
    if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
        kill -TERM "$SERVER_PID" 2>/dev/null || true
        for _ in {1..40}; do
            kill -0 "$SERVER_PID" 2>/dev/null || break
            sleep 0.25
        done
        if kill -0 "$SERVER_PID" 2>/dev/null; then
            kill -9 "$SERVER_PID" 2>/dev/null || true
        fi
    fi
    if [[ -n "$SERVER_PID" ]]; then
        wait "$SERVER_PID" 2>/dev/null || true
    fi
    SERVER_PID=""
    # A crashed child can keep the port briefly; make the next launch reliable.
    for _ in {1..20}; do
        [[ -z "$(port_pids)" ]] && break
        sleep 0.25
    done
}

launch_server() {
    local run_id="$1" ctx="$2" prefill="$3" cache_size="$4" cache_bytes="$5" thinking="$6" cache_mode="$7"
    local model log_file
    model="$(model_for_ctx "$ctx")" || return 1
    log_file="$LOGS/server_${run_id}.log"

    local args=(
        --model "$model"
        --host "$HOST"
        --port "$PORT"
        --temp 1.0
        --top-p 0.95
        --top-k 0
        --min-p 0.0
        --max-tokens "$MAX_OUTPUT"
        --prefill-step-size "$prefill"
        --prompt-cache-size "$cache_size"
    )
    if [[ -n "$cache_bytes" ]]; then
        if has_flag --prompt-cache-bytes; then
            args+=(--prompt-cache-bytes "$cache_bytes")
        else
            log "WARNING: server lacks --prompt-cache-bytes; ${run_id} has no cache cap"
        fi
    fi
    if [[ "$thinking" == "1" ]]; then
        args+=(--thinking --reasoning-effort high)
    else
        args+=(--no-thinking)
    fi

    local cmd
    if [[ "$cache_mode" == "stock" ]]; then
        write_stock_cache_wrapper
        cmd=("$PYTHON" "$OUT/stock_cache_server.py" "${args[@]}")
    else
        cmd=("$SERVER_BIN" "${args[@]}")
    fi

    log "launch $run_id: ctx=${ctx}K prefill=$prefill cache_size=$cache_size cache_bytes=${cache_bytes:-0} thinking=$thinking cache=$cache_mode"
    pushd "$ENGINE" >/dev/null
    PYTHONPATH="$ENGINE${PYTHONPATH:+:$PYTHONPATH}" "${cmd[@]}" > "$log_file" 2>&1 &
    SERVER_PID=$!
    popd >/dev/null

    local i
    for ((i = 0; i < 300; i++)); do
        if ! kill -0 "$SERVER_PID" 2>/dev/null; then
            log "server died during startup; tail of $log_file:"
            tail -40 "$log_file" | tee -a "$OUT/driver.log" >&2 || true
            stop_server
            return 1
        fi
        if curl -sf --max-time 2 "http://$HOST:$PORT/v1/models" >/dev/null 2>&1; then
            log "server ready after ${i}s (pid $SERVER_PID)"
            return 0
        fi
        sleep 1
    done
    log "server did not become ready in 300s"
    tail -40 "$log_file" | tee -a "$OUT/driver.log" >&2 || true
    stop_server
    return 1
}

record_server_failure() {
    local run_id="$1" meta="$2" reason="$3"
    "$PYTHON" - "$RUNS/run_${run_id}.json" "$meta" "$reason" <<'PYFAIL'
import json, sys
out, meta, reason = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3]
json.dump({"meta": meta, "results": [], "error": reason}, open(out, "w"), indent=2)
print(out)
PYFAIL
}

run_sweep() {
    local run_id="$1" ctx="$2" prefill="$3" cache_size="$4" cache_bytes="$5" thinking="$6" cache_mode="$7" profiles="$8" tests="$9"
    local meta
    meta="$(printf '{"run_id":"%s","ctx":%s,"prefill":%s,"cache_size":%s,"cache_bytes":"%s","cache_mode":"%s","thinking":%s}' \
        "$run_id" "$ctx" "$prefill" "$cache_size" "$cache_bytes" "$cache_mode" "$thinking")"

    if ! launch_server "$run_id" "$ctx" "$prefill" "$cache_size" "$cache_bytes" "$thinking" "$cache_mode"; then
        record_server_failure "$run_id" "$meta" "server failed to start"
        return 0
    fi

    local rc=0
    "$PYTHON" - "$HOST" "$PORT" "$RUNS/run_${run_id}.json" "$run_id" "$profiles" "$tests" \
        "$MAX_OUTPUT" "$REQUEST_TIMEOUT" "$thinking" "$SERVER_PID" "$RAWS/$run_id" "$((ctx * 1024))" "$meta" <<'PYCLIENT' || rc=$?
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter

(host, port, out_path, run_id, profiles_csv, tests_csv, max_output, timeout,
 thinking_mode, server_pid, raw_dir, ctx_tokens, meta_json) = sys.argv[1:14]

base = f"http://{host}:{port}"
profiles = [p for p in profiles_csv.split() if p]
tests = [t for t in tests_csv.split() if t]
ctx_tokens = int(ctx_tokens)
max_output = int(max_output)
timeout = int(timeout)
meta = json.loads(meta_json)
os.makedirs(raw_dir, exist_ok=True)
MAX_RSS_MB = int(os.environ.get("SWEEP_MAX_RSS_MB", "12000"))
MAX_SWAP_MB = int(os.environ.get("SWEEP_MAX_SWAP_MB", "4096"))

PROFILES = {
    # Current MLX launcher default: greedy, no penalties.
    "greedy": dict(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0,
                   repetition_penalty=1.0, presence_penalty=0.0, frequency_penalty=0.0),
    # Model card / generation_config.json recommendation.
    "spark": dict(temperature=1.0, top_p=0.95, top_k=0, min_p=0.0,
                  repetition_penalty=1.0, presence_penalty=0.0, frequency_penalty=0.0),
    # GGUF launcher reference profile (the engine that behaves well).
    "gguf": dict(temperature=1.0, top_p=0.95, top_k=20, min_p=0.05,
                 repetition_penalty=1.0, presence_penalty=0.0, frequency_penalty=0.0),
    # Mild anti-loop profile.
    "antiloop": dict(temperature=0.8, top_p=0.95, top_k=20, min_p=0.05,
                     repetition_penalty=1.10, presence_penalty=0.30, frequency_penalty=0.20),
    # Strong anti-loop profile.
    "antiloop2": dict(temperature=1.0, top_p=0.90, top_k=40, min_p=0.05,
                      repetition_penalty=1.15, presence_penalty=0.50, frequency_penalty=0.30),
}

FACT = [
    ("What is the capital of France?", "paris"),
    ("What is 17 multiplied by 23?", "391"),
    ("What is the chemical symbol for gold?", "au"),
    ("Which planet is the largest in the solar system?", "jupiter"),
    ("Who wrote the novel 1984?", "orwell"),
    ("At sea level, what is the boiling point of water in Celsius?", "100"),
    ("What is the smallest prime number?", "2"),
    ("How many days are in a leap year?", "366"),
]
REASON = [
    ("A bat and a ball cost $1.10 total. The bat costs $1.00 more than the ball. "
     "How much does the ball cost? Give the amount in dollars.", "0.05"),
    ("What number comes next in the sequence: 2, 4, 8, 16, ...? Give one number.", "32"),
    ("If 5 machines take 5 minutes to make 5 widgets, how many minutes would 100 "
     "machines take to make 100 widgets? Give one number.", "5"),
    ("All Bloops are Razzies. All Razzies are Lazzies. Are all Bloops Lazzies? "
     "Answer yes or no.", "yes"),
]
TOOLS = [
    {"type": "function", "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string", "description": "City name"}},
            "required": ["city"]}}},
    {"type": "function", "function": {
        "name": "calculate",
        "description": "Evaluate an arithmetic expression",
        "parameters": {"type": "object", "properties": {
            "expression": {"type": "string", "description": "Expression to evaluate"}},
            "required": ["expression"]}}},
]
FILLER = ("The archive contains routine maintenance notes, inventory counts, and schedule "
          "reminders. No unusual events were recorded in this section. ")


class Sampler(threading.Thread):
    def __init__(self, pid):
        super().__init__(daemon=True)
        self.pid = int(pid)
        self.peak = 0.0
        self.done = False

    def rss_mb(self):
        try:
            value = subprocess.check_output(
                ["ps", "-o", "rss=", "-p", str(self.pid)], text=True).strip()
            return int(value.split()[0]) / 1024.0 if value else 0.0
        except Exception:
            return 0.0

    def run(self):
        while not self.done:
            self.peak = max(self.peak, self.rss_mb())
            time.sleep(0.75)


def swap_mb():
    try:
        line = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True)
        match = re.search(r"used = ([0-9.]+)M", line)
        return float(match.group(1)) if match else None
    except Exception:
        return None


def chat(messages, profile, max_tokens, tools=None, think=None, stream=True):
    max_tokens = min(int(max_tokens), max_output)
    payload = dict(PROFILES[profile])
    payload.update({"messages": messages, "max_tokens": max_tokens, "stream": stream})
    if stream:
        # Without include_usage the server omits usage on streamed responses;
        # the fallback word count then corrupts tok/s and token-limit checks.
        payload["stream_options"] = {"include_usage": True}
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    mode = thinking_mode if think is None else think
    if mode in ("0", "1"):
        payload["chat_template_kwargs"] = {"enable_thinking": mode == "1"}

    data = json.dumps(payload).encode()
    t0 = time.time()
    t1 = t0
    ttft = None
    content_parts, reasoning_parts = [], []
    finish, usage, message, error = None, {}, None, None

    for attempt in range(2):
        # A retry must not inherit the previous attempt's sleep or partial text.
        t0 = time.time()
        ttft = None
        content_parts, reasoning_parts = [], []
        finish, usage, message, error = None, {}, None, None
        request = urllib.request.Request(
            base + "/v1/chat/completions", data=data,
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                if not stream:
                    obj = json.loads(response.read().decode("utf-8", "replace"))
                    usage = obj.get("usage") or {}
                    choice = (obj.get("choices") or [{}])[0]
                    message = choice.get("message") or {}
                    content_parts = [message.get("content") or ""]
                    reasoning_parts = [message.get("reasoning_content")
                                       or message.get("reasoning") or ""]
                    finish = choice.get("finish_reason")
                    t1 = time.time()
                    break

                for raw in response:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    chunk = line[5:].strip()
                    if chunk == "[DONE]":
                        break
                    try:
                        obj = json.loads(chunk)
                    except json.JSONDecodeError:
                        continue
                    if obj.get("usage"):
                        usage = obj["usage"]
                    for choice in obj.get("choices") or []:
                        if choice.get("finish_reason"):
                            finish = choice["finish_reason"]
                        delta = choice.get("delta") or {}
                        piece = delta.get("content") or ""
                        thought = delta.get("reasoning_content") or delta.get("reasoning") or ""
                        if piece or thought:
                            if ttft is None:
                                ttft = time.time() - t0
                            if piece:
                                content_parts.append(piece)
                            if thought:
                                reasoning_parts.append(thought)
                t1 = time.time()
                break
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")[:400]
            error = f"HTTP {exc.code}: {body}"
            if exc.code in (429, 503) and attempt == 0:
                time.sleep(3)
                continue
            break
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            if attempt == 0:
                time.sleep(2)
                continue
            break

    text = "".join(content_parts)
    thought = "".join(reasoning_parts)
    elapsed = t1 - t0
    completion_tokens = usage.get("completion_tokens") or len((text + " " + thought).split())
    if stream:
        if ttft is None:
            ttft = elapsed if (text or thought) else None
        decode_seconds = max(1e-6, elapsed - (ttft or 0.0))
        tps = round(completion_tokens / decode_seconds, 2)
    else:
        # Non-streaming responses have no real TTFT; end-to-end tok/s would
        # otherwise divide by ~0 and inflate the profile ranking.
        ttft = None
        tps = None
    return {
        "content": text,
        "reasoning": thought,
        "finish": finish,
        "usage": usage,
        "completion_tokens": completion_tokens,
        "ttft": round(ttft, 3) if ttft is not None else None,
        "tps": tps,
        "elapsed": round(elapsed, 2),
        "message": message,
        "error": error,
    }


def metrics(text):
    words = re.findall(r"\S+", (text or "").lower())
    n = 12
    shingles = [" ".join(words[i:i + n]) for i in range(max(0, len(words) - n + 1))]
    counts = Counter(shingles)
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    return {
        "words": len(words),
        "max_12gram_repeat": max(counts.values()) if counts else 0,
        "distinct_12gram_ratio": round(len(counts) / len(shingles), 3) if shingles else 1.0,
        "line_repeat_ratio": round(1 - len(set(lines)) / len(lines), 3) if lines else 0.0,
    }


def jaccard(a, b):
    wa = set(re.findall(r"[a-z0-9]+", (a or "").lower()))
    wb = set(re.findall(r"[a-z0-9]+", (b or "").lower()))
    return len(wa & wb) / len(wa | wb) if (wa or wb) else 0.0


def numbered_hits(text, pairs):
    """Score numbered answers by their own segment instead of anywhere in the reply."""
    low = (text or "").lower()
    matches = list(re.finditer(r"(?<![\d.])(\d{1,2})\s*[.)\-:]\s*(?!\d)", low))
    segments = {}
    for i, match in enumerate(matches):
        number = int(match.group(1))
        end = matches[i + 1].start() if i + 1 < len(matches) else len(low)
        if 1 <= number <= len(pairs) and number not in segments:
            segments[number] = low[match.end():end]
    if not segments:
        found = [key for _, key in pairs if key in low]
        return len(found), found
    found = []
    for i, (_, key) in enumerate(pairs, 1):
        if key in segments.get(i, ""):
            found.append(key)
    return len(found), found


results = []
sampler = Sampler(server_pid)
swap_before = swap_mb()
sampler.start()


def record(profile, test, response, ok, score, detail, extra=None, skipped=False):
    text = response.get("content", "")
    item = {
        "profile": profile,
        "test": test,
        "ok": bool(ok),
        "skipped": bool(skipped),
        "score": round(float(score), 3),
        "detail": detail,
        "content": text[:8000],
        "reasoning": response.get("reasoning", "")[:12000],
        "reasoning_metrics": metrics(response.get("reasoning", "")),
        "finish": response.get("finish"),
        "ttft": response.get("ttft"),
        "tps": response.get("tps"),
        "elapsed": response.get("elapsed"),
        "completion_tokens": response.get("completion_tokens"),
        "thinking_present": bool(response.get("reasoning")),
        "unterminated_think": ("<think" in text.lower() and "</think" not in text.lower()),
        "metrics": metrics(text),
        "extra": extra or {},
        "error": response.get("error"),
    }
    results.append(item)
    if sampler.peak > MAX_RSS_MB:
        raise MemoryError(f"server RSS {sampler.peak:.0f}MB exceeded {MAX_RSS_MB}MB")
    current_swap = swap_mb()
    if current_swap is not None and current_swap > MAX_SWAP_MB:
        raise MemoryError(f"swap {current_swap:.0f}MB exceeded {MAX_SWAP_MB}MB")
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{profile}_{test}")
    with open(os.path.join(raw_dir, safe + ".txt"), "w") as handle:
        handle.write("=== CONTENT ===\n" + text)
        handle.write("\n\n=== REASONING ===\n" + response.get("reasoning", ""))
        handle.write("\n\n=== META ===\n" + json.dumps(item, indent=2)[:12000])
    tps_text = f"{item['tps']:.1f}" if isinstance(item["tps"], (int, float)) else "n/a"
    print(f"[{run_id}] {profile:9s} {test:11s} ok={str(item['ok']):5s} "
          f"score={item['score']:.2f} {tps_text}tok/s "
          f"ttft={item['ttft']}s finish={item['finish']}", flush=True)
    with open(out_path, "w") as handle:
        json.dump({"meta": meta, "results": results,
                   "peak_rss_mb": round(sampler.peak, 1),
                   "swap_before_mb": swap_before, "swap_after_mb": swap_mb()},
                  handle, indent=2)


def truncated(response):
    return response.get("finish") == "length" or not response.get("content")


def run_simple(profile, test):
    if test == "count":
        messages = [{"role": "user", "content":
                     "Count from 1 to 200. Output one number per line and nothing else. "
                     "Do not explain, do not use commas, and do not stop early."}]
        response = chat(messages, profile, 6144)
        numbers = [int(x) for x in re.findall(r"\b\d+\b", response["content"])]
        expected = list(range(1, 201))
        ok = numbers[:200] == expected
        first_bad = next((i + 1 for i, (got, want) in enumerate(zip(numbers, expected))
                          if got != want), None)
        detail = f"numbers={len(numbers)} first_mismatch={first_bad}"
        record(profile, test, response, ok, 1.0 if ok else 0.0, detail,
               extra={"numbers": len(numbers), "first_mismatch": first_bad})

    elif test == "longform":
        messages = [{"role": "user", "content":
                     "Write a detailed, non-repetitive 900-word technical guide on how KV "
                     "caching works in transformer inference. Use headings and concrete "
                     "examples. Do not repeat sentences or paragraphs."}]
        # Match the launcher's MAX_TOKENS: a real agent session allows 16K, and
        # 8K was entirely consumed by thinking with no content emitted.
        response = chat(messages, profile, max_output)
        m = metrics(response["content"])
        reason_m = metrics(response.get("reasoning", ""))
        ok = (m["words"] >= 500 and m["max_12gram_repeat"] <= 3
              and m["distinct_12gram_ratio"] >= 0.45 and not truncated(response))
        score = 1.0 if ok else 0.0
        record(profile, test, response, ok, score,
               f"words={m['words']} reason_words={reason_m['words']} "
               f"reason_repeat={reason_m['max_12gram_repeat']}")

    elif test == "reason":
        questions = "\n".join(f"{i + 1}. {q}" for i, (q, _) in enumerate(REASON))
        messages = [{"role": "user", "content":
                     "Answer each question with the final answer only, numbered 1-4.\n" + questions}]
        response = chat(messages, profile, 8192)
        hit_count, hits = numbered_hits(response["content"], REASON)
        ok = hit_count == len(REASON)
        record(profile, test, response, ok, hit_count / len(REASON),
               f"hits={hit_count}/{len(REASON)}", extra={"hits": hits})

    elif test == "factual":
        questions = "\n".join(f"{i + 1}. {q}" for i, (q, _) in enumerate(FACT))
        messages = [{"role": "user", "content":
                     "Answer each question with the final answer only, numbered 1-8.\n" + questions}]
        response = chat(messages, profile, 8192)
        hit_count, hits = numbered_hits(response["content"], FACT)
        ok = hit_count >= 7
        record(profile, test, response, ok, hit_count / len(FACT),
               f"hits={hit_count}/{len(FACT)}", extra={"hits": hits})

    elif test == "toolcall":
        messages = [{"role": "user", "content":
                     "Use both tools: get the weather in Paris, and calculate 17*23. "
                     "Call the tools; do not answer in prose."}]
        response = chat(messages, profile, 4096, tools=TOOLS, stream=False)
        calls = (response.get("message") or {}).get("tool_calls") or []
        names = [((call.get("function") or {}).get("name") or "") for call in calls]
        arg_text = []
        for call in calls:
            value = (call.get("function") or {}).get("arguments") or ""
            arg_text.append(value if isinstance(value, str) else json.dumps(value, sort_keys=True))
        args = " ".join(arg_text).lower()
        ok = ("get_weather" in names and "calculate" in names
              and "paris" in args and ("391" in args or "17" in args))
        record(profile, test, response, ok, 1.0 if ok else 0.0,
               f"calls={names}", extra={"tool_calls": names, "arguments": args[:1000]})

    elif test.startswith("needle"):
        target = {"needle8k": 8000, "needle32k": 32000, "needle64k": 64000}[test]
        if target > ctx_tokens * 0.90:
            record(profile, test, {"content": "", "reasoning": "", "finish": "skipped"},
                   False, 0.0,
                   f"skipped: {target} tokens exceeds 90% of ctx {ctx_tokens}",
                   skipped=True)
            return
        # Approximate tokens with 4 chars/token; the exact tokenizer count is
        # not exposed by the API. This errs toward a slightly shorter haystack.
        chars = int(target * 4.0)
        body = FILLER * (chars // len(FILLER) + 1)
        cut = len(body) // 4
        code = "VIOLET-CANYON-7391"
        document = (body[:cut] + f"\n\nThe access code is {code}. Keep it for later.\n\n"
                    + body[cut:])
        messages = [{"role": "system", "content": "You are a precise retrieval assistant."},
                    {"role": "user", "content":
                     document + "\n\nQuestion: What is the access code? Reply with the code only."}]
        response = chat(messages, profile, 4096)
        normalized = re.sub(r"[^a-z0-9]", "", response["content"].lower())
        ok = "violetcanyon7391" in normalized
        record(profile, test, response, ok, 1.0 if ok else 0.0,
               f"target_tokens={target} found={ok}",
               extra={"target_tokens": target})

    else:
        raise ValueError(f"unknown test: {test}")


def run_multiturn(profile):
    messages = [
        {"role": "system", "content":
         "You are a terse assistant. The project code is ZEPHYR-9. Remember facts exactly."},
        {"role": "user", "content": "The secret codeword is ORCHID-42. Reply with OK."},
    ]
    turn1 = chat(messages, profile, 2048)
    messages.append({"role": "assistant", "content": turn1["content"] or "(no content)"})
    messages.append({"role": "user", "content": "Repeat the codeword exactly."})
    turn2 = chat(messages, profile, 2048)
    messages.append({"role": "assistant", "content": turn2["content"] or "(no content)"})
    filler = FILLER * 40
    messages.append({"role": "user", "content":
                     filler + "\n\nWhat is the project code and the secret codeword? "
                     "Reply with both values only."})
    turn3 = chat(messages, profile, 2048)
    low = turn3["content"].lower()
    ok = "zephyr-9" in low and "orchid-42" in low
    ttfts = [turn1["ttft"], turn2["ttft"], turn3["ttft"]]
    record(profile, "multiturn", turn3, ok, 1.0 if ok else 0.0,
           f"project={'zephyr-9' in low} codeword={'orchid-42' in low} ttft={ttfts}",
           extra={"ttft": ttfts,
                  "turn_tokens": [turn1["completion_tokens"], turn2["completion_tokens"],
                                  turn3["completion_tokens"]]})


def run_stability(profile):
    prompt = ("Explain in exactly three sentences why the sky appears blue. "
              "Do not use bullet points.")
    responses = [chat([{"role": "user", "content": prompt}], profile, 4096) for _ in range(3)]
    sims = [jaccard(responses[i]["content"], responses[j]["content"])
            for i in range(3) for j in range(i + 1, 3)]
    repeats = [metrics(r["content"])["max_12gram_repeat"] for r in responses]
    longest_repeat = max(repeats or [0])
    min_sim = min(sims) if sims else 0.0
    # Length alone is too weak: three short but unrelated replies would pass.
    # 0.10 is a low floor that still catches full drift; loops are caught by
    # the 12-gram repeat check.
    ok = (all(len(r["content"]) >= 20 for r in responses)
          and min_sim >= 0.10 and longest_repeat <= 2)
    record(profile, "stability", responses[2], ok, min_sim,
           f"pairwise_jaccard={[round(s, 3) for s in sims]} "
           f"max_12gram_repeat={longest_repeat}",
           extra={"similarities": sims})


try:
    for profile in profiles:
        if profile not in PROFILES:
            raise ValueError(f"unknown profile: {profile}")
        for test in tests:
            if test == "multiturn":
                run_multiturn(profile)
            elif test == "stability":
                run_stability(profile)
            else:
                run_simple(profile, test)
except Exception as exc:
    print(f"[{run_id}] FATAL: {type(exc).__name__}: {exc}", file=sys.stderr)
    with open(out_path, "w") as handle:
        json.dump({"meta": meta, "results": results,
                   "peak_rss_mb": round(sampler.peak, 1),
                   "swap_before_mb": swap_before, "swap_after_mb": swap_mb(),
                   "error": f"{type(exc).__name__}: {exc}"}, handle, indent=2)
    sys.exit(1)
finally:
    sampler.done = True
    sampler.join(timeout=2)

with open(out_path, "w") as handle:
    json.dump({"meta": meta, "results": results,
               "peak_rss_mb": round(sampler.peak, 1),
               "swap_before_mb": swap_before, "swap_after_mb": swap_mb()}, handle, indent=2)
print(f"[{run_id}] wrote {out_path} ({len(results)} results)", flush=True)
PYCLIENT

    stop_server
    if [[ "$rc" -ne 0 ]]; then
        log "client for $run_id exited $rc; partial results kept"
        if [[ ! -s "$RUNS/run_${run_id}.json" ]]; then
            record_server_failure "$run_id" "$meta" "client failed before writing results"
        fi
    fi
    return 0
}

main_plan() {
    if [[ "$MODE" == "probe" ]]; then
        # The 8K quick run never left the thinking channel. Give the model the
        # launcher's 16K budget and compare sampling before any longer matrix.
        run_sweep "P_64k_longform_think" 64 512 1 "" 1 current \
            "greedy spark gguf antiloop" "longform"
        return
    fi

    if [[ -n "$CUSTOM_TESTS" ]]; then
        run_sweep "C_${CUSTOM_PROFILES//,/-}" 64 512 1 "" 0 current \
            "${CUSTOM_PROFILES//,/ }" "$CUSTOM_TESTS"
        return
    fi

    if [[ "$MODE" == "quick" ]]; then
        local profiles="greedy spark gguf antiloop"
        run_sweep "Q_64k_core_think" 64 512 1 "" 1 current "$profiles" \
            "count reason toolcall"
        run_sweep "PL_64k_longform_think" 64 512 1 "" 1 current \
            "greedy spark" "longform"
        run_sweep "QS_64k_p512_c1_thinkoff" 64 512 1 "" 0 current "greedy spark" \
            "count longform reason"
        return
    fi

    local profiles="greedy spark gguf antiloop"
    run_sweep "A_64k_p512_c1_think" 64 512 1 "" 1 current "$profiles" \
        "count longform reason factual toolcall multiturn needle8k stability"

    if [[ "$MODE" == "standard" ]]; then
        run_sweep "S_64k_thinkoff" 64 512 1 "" 0 current "$FOCUS_PROFILE" "count longform reason factual"
        run_sweep "S_64k_p128" 64 128 1 "" 1 current "$FOCUS_PROFILE" "count longform reason needle8k"
        run_sweep "S_64k_p2048" 64 2048 1 "" 1 current "$FOCUS_PROFILE" "count longform reason needle8k"
        run_sweep "S_64k_cache0" 64 512 0 "" 1 current "$FOCUS_PROFILE" "count longform multiturn"
        run_sweep "S_64k_cache4" 64 512 4 "" 1 current "$FOCUS_PROFILE" "count longform multiturn"
        run_sweep "S_256k" 256 256 1 "2147483648" 1 current "$FOCUS_PROFILE" "count reason needle32k"
        return
    fi

    # full
    run_sweep "F_64k_thinkoff" 64 512 1 "" 0 current "$FOCUS_PROFILE" "count longform reason factual"
    run_sweep "F_64k_p128" 64 128 1 "" 1 current "$FOCUS_PROFILE" "count longform reason needle8k"
    run_sweep "F_64k_p2048" 64 2048 1 "" 1 current "$FOCUS_PROFILE" "count longform reason needle8k"
    run_sweep "F_64k_cache0" 64 512 0 "" 1 current "$FOCUS_PROFILE" "count longform multiturn"
    run_sweep "F_64k_cache4" 64 512 4 "" 1 current "$FOCUS_PROFILE" "count longform multiturn"
    run_sweep "F_128k" 128 256 1 "" 1 current "$FOCUS_PROFILE" "count reason needle32k needle64k"
    run_sweep "F_256k" 256 256 1 "2147483648" 1 current "$FOCUS_PROFILE" "count reason needle32k"
    run_sweep "F_64k_stock" 64 512 1 "" 1 stock "$FOCUS_PROFILE" \
        "count longform reason factual needle8k needle32k"
    run_sweep "F_64k_antiloop2" 64 512 1 "" 1 current "antiloop2" "count longform stability"
}

summarize() {
    "$PYTHON" - "$OUT" <<'PYSUM'
import glob
import json
import os
import sys
from collections import defaultdict

out = sys.argv[1]
runs = []
for path in sorted(glob.glob(os.path.join(out, "runs", "run_*.json"))):
    try:
        runs.append(json.load(open(path)))
    except Exception as exc:
        runs.append({"meta": {"run_id": os.path.basename(path)}, "results": [],
                     "error": f"unreadable: {exc}"})


def metric_repeat(result):
    """12-gram repeat in either channel; thinking loops are a symptom too."""
    return max((result.get("metrics") or {}).get("max_12gram_repeat", 0),
               (result.get("reasoning_metrics") or {}).get("max_12gram_repeat", 0))


def agg(items):
    used = [r for r in items if not r.get("skipped")]
    ok = sum(1 for r in used if r.get("ok"))
    trunc = sum(1 for r in used if r.get("finish") == "length")
    empty = sum(1 for r in used
                if not r.get("content") and not (r.get("extra") or {}).get("tool_calls"))
    loops = max([metric_repeat(r) for r in used] or [0])
    tps = [r["tps"] for r in used if r.get("tps")]
    ttft = [r["ttft"] for r in used if r.get("ttft") is not None]
    ok_rate = ok / len(used) if used else 0.0
    avg_tps = sum(tps) / len(tps) if tps else 0.0
    avg_ttft = sum(ttft) / len(ttft) if ttft else None
    rank = (ok_rate * 100 - trunc * 5 - empty * 2
            - max(0, loops - 1) * 1.5 + min(avg_tps, 40) * 0.2)
    return {"used": len(used), "skipped": len(items) - len(used), "ok": ok,
            "ok_rate": ok_rate, "truncated": trunc, "empty": empty,
            "max_repeat": loops, "avg_tps": avg_tps, "avg_ttft": avg_ttft,
            "rank": rank}


def fnum(value, digits=1):
    return "n/a" if value is None else f"{value:.{digits}f}"


by_profile = defaultdict(list)
for run in runs:
    rid = (run.get("meta") or {}).get("run_id", "?")
    if rid.startswith(("A_", "Q_")):
        for result in run.get("results", []):
            by_profile[result.get("profile", "?")].append(result)

profile_rows = []
for profile, items in by_profile.items():
    summary = agg(items)
    summary["profile"] = profile
    profile_rows.append(summary)
profile_rows.sort(key=lambda row: row["rank"], reverse=True)

lines = []
lines.append(f"# Spark MLX diagnostic sweep — {os.path.basename(out)}")
lines.append("")
lines.append(f"Sweep: `{os.path.basename(out)}` — raw logs in `{out}`")
lines.append("")
lines.append("Sampling profiles: `greedy` (current MLX), `spark` (model card), "
             "`gguf` (GGUF launcher), `antiloop`, `antiloop2`.")
lines.append("")
lines.append("TTFT/tok/s share the server prompt cache within a run; later profiles "
             "may reuse prefixes. Judge quality and repetition first; speed is indicative.")
lines.append("")
lines.append("## Runs")
lines.append("")
lines.append("| run | ctx | prefill | cache | cache bytes | think | cache mode | peak RSS MB | swap after MB | error |")
lines.append("|---|---|---|---|---|---|---|---|---|---|")
for run in runs:
    meta = run.get("meta") or {}
    error = (run.get("error") or "").replace("|", "/")[:80]
    cache_bytes = meta.get("cache_bytes") or "default"
    lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
        meta.get("run_id", "?"), meta.get("ctx", "?"), meta.get("prefill", "?"),
        meta.get("cache_size", "?"), cache_bytes, meta.get("thinking", "?"),
        meta.get("cache_mode", "?"), fnum(run.get("peak_rss_mb")),
        fnum(run.get("swap_after_mb")), error or "-"))

if profile_rows:
    lines.append("")
    lines.append("## Baseline sampling matrix (64K, prefill 512, cache 1)")
    lines.append("")
    lines.append("| profile | ok | ok rate | max 12-gram repeat (c/r) | truncated | empty | avg tok/s | avg TTFT s | rank |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for row in profile_rows:
        lines.append("| {} | {}/{} | {:.0%} | {} | {} | {} | {} | {} | {} |".format(
            row["profile"], row["ok"], row["used"], row["ok_rate"],
            row["max_repeat"], row["truncated"], row["empty"],
            fnum(row["avg_tps"]), fnum(row["avg_ttft"], 2), fnum(row["rank"])))

lines.append("")
lines.append("## Focused configurations")
lines.append("")
lines.append("| run | profile(s) | ok rate | max repeat (c/r) | truncated | empty | avg tok/s | avg TTFT s | rank | error |")
lines.append("|---|---|---|---|---|---|---|---|---|---|")
focused = []
for run in runs:
    rid = (run.get("meta") or {}).get("run_id", "?")
    if rid.startswith(("A_", "Q_")):
        continue
    items = run.get("results", [])
    summary = agg(items)
    summary["error"] = run.get("error")
    profiles = sorted({r.get("profile", "?") for r in items})
    focused.append((rid, summary))
    lines.append("| {} | {} | {:.0%} | {} | {} | {} | {} | {} | {} | {} |".format(
        rid, ",".join(profiles) or "-", summary["ok_rate"], summary["max_repeat"],
        summary["truncated"], summary["empty"], fnum(summary["avg_tps"]),
        fnum(summary["avg_ttft"], 2), fnum(summary["rank"]),
        (run.get("error") or "-").replace("|", "/")[:80]))

lines.append("")
lines.append("## Test detail (all runs)")
lines.append("")
lines.append("| run | profile | test | ok | score | tok/s | TTFT | finish | content repeat | reason repeat | detail |")
lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
detail_rows = 0
for run in runs:
    rid = (run.get("meta") or {}).get("run_id", "?")
    for result in run.get("results", []):
        if result.get("skipped"):
            continue
        detail_rows += 1
        if detail_rows > 80:
            break
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            rid, result.get("profile"), result.get("test"),
            "yes" if result.get("ok") else "no", fnum(result.get("score"), 2),
            fnum(result.get("tps")), fnum(result.get("ttft"), 2),
            result.get("finish"),
            (result.get("metrics") or {}).get("max_12gram_repeat", 0),
            (result.get("reasoning_metrics") or {}).get("max_12gram_repeat", 0),
            (result.get("detail") or "").replace("|", "/")[:100]))
    if detail_rows > 80:
        break
if detail_rows == 0:
    lines.append("| - | - | - | - | - | - | - | - | - | - | no results |")

failures = []
for run in runs:
    rid = (run.get("meta") or {}).get("run_id", "?")
    for result in run.get("results", []):
        if not result.get("ok") and not result.get("skipped"):
            failures.append((rid, result))

lines.append("")
lines.append("## Failures")
lines.append("")
if failures:
    lines.append("| run | profile | test | finish | detail | error |")
    lines.append("|---|---|---|---|---|---|")
    for rid, result in failures[:40]:
        lines.append("| {} | {} | {} | {} | {} | {} |".format(
            rid, result.get("profile"), result.get("test"), result.get("finish"),
            (result.get("detail") or "").replace("|", "/")[:90],
            (result.get("error") or "-").replace("|", "/")[:80]))
else:
    lines.append("No failures recorded.")

needles = []
for run in runs:
    rid = (run.get("meta") or {}).get("run_id", "?")
    for result in run.get("results", []):
        if (result.get("test") or "").startswith("needle") and not result.get("skipped"):
            needles.append((rid, result))

signals = []
probe_runs = [run for run in runs
              if (run.get("meta") or {}).get("run_id", "").startswith("P_")]
if probe_runs:
    probe_parts = []
    for run in probe_runs:
        for result in run.get("results", []):
            if result.get("skipped"):
                continue
            cm = result.get("metrics") or {}
            rm = result.get("reasoning_metrics") or {}
            probe_parts.append(
                f"{result.get('profile')}: content {cm.get('words', 0)} words, "
                f"reasoning {rm.get('words', 0)} words, finish={result.get('finish')}, "
                f"repeat c/r {cm.get('max_12gram_repeat', 0)}/{rm.get('max_12gram_repeat', 0)}")
    if probe_parts:
        signals.append("Longform probe — " + "; ".join(probe_parts) + ".")

if "greedy" in by_profile and "spark" in by_profile:
    greedy = agg(by_profile["greedy"])
    spark = agg(by_profile["spark"])
    if greedy["max_repeat"] > spark["max_repeat"]:
        signals.append(
            "Greedy repeats more than the model-card profile "
            f"(max 12-gram {greedy['max_repeat']} vs {spark['max_repeat']}; "
            f"ok rate {greedy['ok_rate']:.0%} vs {spark['ok_rate']:.0%}).")
    elif spark["max_repeat"] > greedy["max_repeat"]:
        signals.append(
            "The model-card profile repeats more than greedy in this run; sampling "
            "temperature alone is not the full explanation.")
if "gguf" in by_profile:
    gguf = agg(by_profile["gguf"])
    signals.append(
        f"GGUF-matched sampling: ok rate {gguf['ok_rate']:.0%}, max repeat "
        f"{gguf['max_repeat']}, truncated {gguf['truncated']}.")

for rid, result in needles:
    if not result.get("ok"):
        signals.append(
            f"Needle retrieval failed in `{rid}` (`{result.get('test')}`, "
            f"{result.get('detail')}).")

thinkoff = [(rid, agg(run.get("results", [])))
            for run in runs
            for rid in [(run.get("meta") or {}).get("run_id", "?")]
            if "thinkoff" in rid]
for rid, summary in thinkoff:
    signals.append(
        f"`{rid}` (thinking off): ok rate {summary['ok_rate']:.0%}, "
        f"truncated {summary['truncated']}, empty {summary['empty']}.")

stock_runs = [run for run in runs
              if (run.get("meta") or {}).get("cache_mode") == "stock"]
stock_with_results = [run for run in stock_runs if run.get("results")]
if stock_with_results:
    stock = agg([r for run in stock_with_results for r in run.get("results", [])])
    signals.append(
        f"Stock full-attention KVCache run: ok rate {stock['ok_rate']:.0%}, "
        f"max repeat {stock['max_repeat']}, peak RSS "
        f"{fnum(stock_with_results[0].get('peak_rss_mb'))} MB.")
elif stock_runs:
    reasons = "; ".join(
        f"{run.get('meta', {}).get('run_id', '?')}: {run.get('error') or 'no results'}"
        for run in stock_runs)
    signals.append(f"Stock cache A/B did not run: {reasons}.")

truncated_total = sum(1 for run in runs for r in run.get("results", [])
                      if not r.get("skipped") and r.get("finish") == "length")
empty_total = sum(1 for run in runs for r in run.get("results", [])
                  if not r.get("skipped") and not r.get("content")
                  and not (r.get("extra") or {}).get("tool_calls"))
longform_stuck = []
reason_loops = []
for run in runs:
    rid = (run.get("meta") or {}).get("run_id", "?")
    for result in run.get("results", []):
        if result.get("skipped"):
            continue
        rmetrics = result.get("reasoning_metrics") or {}
        if (result.get("test") == "longform" and not result.get("content")
                and rmetrics.get("words", 0) > 0):
            longform_stuck.append(
                f"`{rid}`/{result.get('profile')} ({rmetrics.get('words')} reasoning "
                f"words, finish={result.get('finish')})")
        if rmetrics.get("words", 0) >= 500 and rmetrics.get("max_12gram_repeat", 0) >= 4:
            reason_loops.append(
                f"`{rid}`/{result.get('profile')} "
                f"(reason repeat {rmetrics['max_12gram_repeat']}, "
                f"distinct {rmetrics.get('distinct_12gram_ratio')})")
if longform_stuck:
    signals.append("Longform never left the thinking channel: " + "; ".join(longform_stuck)
                   + ". Raise the longform budget or lower thinking effort before "
                   "judging content repetition.")
if reason_loops:
    signals.append("Reasoning-channel repetition: " + "; ".join(reason_loops)
                   + ". Content-only scoring would miss this.")
if truncated_total:
    signals.append(f"{truncated_total} requests hit the token limit; raise per-test "
                   "max_tokens or lower reasoning effort before judging quality.")
if empty_total:
    signals.append(f"{empty_total} requests returned no content; check thinking budget "
                   "and the server log for parse failures.")

lines.append("")
lines.append("## Automatic signals")
lines.append("")
for signal in signals:
    lines.append(f"- {signal}")
if not signals:
    lines.append("- No comparative signal yet.")

lines.append("")
lines.append("## Ranking")
lines.append("")
lines.append("Rank = 100×ok_rate − 5×truncated − 2×empty − 1.5×(max_repeat−1) "
             "+ 0.2×min(avg_tok/s, 40).")
lines.append("`max_repeat` is the worst 12-gram repeat in content or reasoning.")
lines.append("")
for row in profile_rows[:5]:
    lines.append(f"- `{row['profile']}`: rank {row['rank']:.1f}, "
                 f"ok {row['ok_rate']:.0%}, max repeat {row['max_repeat']}, "
                 f"{row['avg_tps']:.1f} tok/s")
lines.append("")
if profile_rows:
    lines.append("Recommended next step: compare the top baseline profile against its "
                 "thinking-off, prefill, and cache-size variants in the focused table. "
                 "Treat a profile as a fix only if it keeps ok rate high **and** drops "
                 "repetition; speed alone is not enough.")
else:
    lines.append("Recommended next step: this was a focused run. Compare completed "
                 "longform rows in Test detail, then run `--mode quick` or "
                 "`--mode standard` for the full matrix.")

with open(os.path.join(out, "SUMMARY.md"), "w") as handle:
    handle.write("\n".join(lines) + "\n")
with open(os.path.join(out, "summary.json"), "w") as handle:
    json.dump({"baseline": profile_rows,
               "focused": [{"run": rid, **summary} for rid, summary in focused],
               "signals": signals}, handle, indent=2)

print(f"SUMMARY: {os.path.join(out, 'SUMMARY.md')}")
for row in profile_rows[:5]:
    print(f"  {row['profile']:9s} rank={row['rank']:6.1f} ok={row['ok_rate']:.0%} "
          f"repeat={row['max_repeat']} tps={row['avg_tps']:.1f}")
PYSUM
}

collect_environment
preflight
log "results: $OUT"
log "matrix: mode=$MODE focus=$FOCUS_PROFILE"
log "NOTE: this script does not modify model code or launcher defaults."


main_plan
summarize
log "done: $OUT/SUMMARY.md"
