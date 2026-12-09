#!/bin/bash
# bench_model_128k.sh — reproducible per-model 128k benchmark driver (llama.cpp, Apple M4/16GB)
# Usage: bench_model_128k.sh MODEL.gguf [TAG]
# Emits markdown table + raw logs under results/llamacpp-128k and logs/llamacpp-128k.
# Idempotent: each invocation writes NEW timestamped artifacts; never edits Plan.md automatically.
set -uo pipefail

BIN="${HOME}/Local_AI/llama.cpp/build/bin"
PRISM_BIN="${HOME}/Local_AI/llama.cpp-prism/build/bin"
RESULTS="${HOME}/Local_AI/benchmark_scripts/results/llamacpp-128k"
LOGS="${HOME}/Local_AI/benchmark_scripts/logs/llamacpp-128k"
WIKI="${HOME}/Local_AI/benchmark_scripts/data/wikitext-2.txt"
PROGRESS="$LOGS/progress.log"

MODEL="${1:?usage: bench_model_128k.sh MODEL.gguf [TAG]}"
TAG="${2:-$(basename "$MODEL" .gguf)}"
CTX="${CTX:-131072}"
THREADS="${THREADS:-4}"
FA="${FA:-on}"
KVK="${KVK:-f16}"
KVV="${KVV:-f16}"
NGL="${NGL:-99}"
LOADMODE="${LOADMODE:-mlock}"
REPS="${REPS:-5}"
EXTRA="${EXTRA:-}"                 # extra args passed to every llama-* call (e.g. --reasoning off)
REASONING="${REASONING:-off}"

# Prism fork for PQ2_0 Bonsai weights
LLAMA_BENCH="$BIN/llama-bench"; LLAMA_CLI="$BIN/llama-cli"; LLAMA_PPL="$BIN/llama-perplexity"
if [[ "$MODEL" == *PQ2_0* || "$MODEL" == *pq2* ]]; then
  LLAMA_BENCH="$PRISM_BIN/llama-bench"; LLAMA_CLI="$PRISM_BIN/llama-cli"; LLAMA_PPL="$PRISM_BIN/llama-perplexity"
fi

mkdir -p "$RESULTS" "$LOGS"
TS=$(date +%Y%m%d_%H%M%S)
RUN="${TAG}_${TS}"
OUT="$RESULTS/${RUN}.md"
RAW="$LOGS/${RUN}"
mkdir -p "$RAW"

logp() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$PROGRESS"; }
note() { echo "$*" | tee -a "$OUT"; }

COMMON_CORE=(-m "$MODEL" -ngl "$NGL" -fa "$FA" -t "$THREADS" -lm "$LOADMODE" -ctk "$KVK" -ctv "$KVV")
COMMON=("${COMMON_CORE[@]}" --reasoning "$REASONING")
EXTRA_ARR=()
if [ -n "$EXTRA" ]; then read -r -a EXTRA_ARR <<< "$EXTRA" || true; fi

mem_snapshot() { sysctl -n vm.swapusage; }

{
  echo "# 128k benchmark — $TAG"
  echo "**When:** $(date)  **Model:** \`$MODEL\`"
  echo "**Engine:** ${LLAMA_BENCH%/*}"
  echo "**Config:** ctx=$CTX ngl=$NGL fa=$FA t=$THREADS lm=$LOADMODE ctk=$KVK ctv=$KVV reasoning=$REASONING reps=$REPS extra='$EXTRA'"
  echo "**Baseline mem:** $(mem_snapshot)"
  echo
} > "$OUT"

logp "START $RUN model=$MODEL ctx=$CTX fa=$FA t=$THREADS ctk=$KVK ctv=$KVV"

########## Phase 1.1 speed short ##########
note "## 1.1 llama-bench speed @ short ctx"
note '```'
"$LLAMA_BENCH" "${COMMON_CORE[@]}" ${EXTRA_ARR[@]+"${EXTRA_ARR[@]}"} -p 512 -n 128 -r "$REPS" 2>&1 | tee -a "$OUT" "$RAW/speed_short.log"
note '```'

########## Phase 1.2 speed @128k depth ##########
note "## 1.2 llama-bench speed @ ${CTX} depth"
note '```'
"$LLAMA_BENCH" "${COMMON_CORE[@]}" ${EXTRA_ARR[@]+"${EXTRA_ARR[@]}"} -p 512 -n 128 -d "$CTX" -r "${REPS_DEPTH:-1}" 2>&1 | tee -a "$OUT" "$RAW/speed_depth.log"
note '```'

########## Phase 1.3 memory @128k ##########
note "## 1.3 memory / no-OOM @ ctx=$CTX"
note '```'
SWAP_BEFORE=$(mem_snapshot)
{ "$LLAMA_CLI" "${COMMON[@]}" ${EXTRA_ARR[@]+"${EXTRA_ARR[@]}"} -c "$CTX" -p "Test" -n 1 --no-warmup -v 2>&1 || true; } | tee "$RAW/mem128k.full.log" | grep -E "kv_cache|kv cache|KV self|KV buffer|llama_context|n_ctx|OOM|error|failed|size =|memory" | tee -a "$OUT" "$RAW/mem128k.log"
echo "swap before: $SWAP_BEFORE" | tee -a "$OUT"
echo "swap after : $(mem_snapshot)" | tee -a "$OUT"
note '```'

########## Phase 1.4 perplexity c512 ##########
note "## 1.4 perplexity WikiText-2 c=512"
note '```'
"$LLAMA_PPL" "${COMMON_CORE[@]}" ${EXTRA_ARR[@]+"${EXTRA_ARR[@]}"} -c 512 -f "$WIKI" --chunks "${PPL_CHUNKS:-128}" 2>&1 | grep -E "perplexity|Final|error" | tee -a "$OUT" "$RAW/ppl_c512.log"
note '```'

########## Phase 1.4b perplexity c=CTX (night-time; gate) ##########
if [ "${SKIP_LONG_PPL:-0}" != "1" ]; then
note "## 1.4 perplexity WikiText-2 c=$CTX"
note '```'
"$LLAMA_PPL" "${COMMON_CORE[@]}" ${EXTRA_ARR[@]+"${EXTRA_ARR[@]}"} -c "$CTX" -f "$WIKI" ${PPL_CHUNKS:+--chunks "$PPL_CHUNKS"} 2>&1 | grep -E "perplexity|Final|error" | tee -a "$OUT" "$RAW/ppl_cCTX.log"
note '```'
fi

########## Phase 1.5 KLD baseline logits ##########
note "## 1.5 KLD reference logits (f16 KV, this config)"
note '```'
"$LLAMA_PPL" -m "$MODEL" -ngl "$NGL" -fa "$FA" -t "$THREADS" -lm "$LOADMODE" -ctk f16 -ctv f16 -c 512 -f "$WIKI" \
   --chunks "${PPL_CHUNKS:-128}" --save-all-logits "$RAW/${TAG}.kvf16.c512.logits" 2>&1 | grep -E "perplexity|Final|error" | tee -a "$OUT" "$RAW/kld_base.log"
note "baseline logits: $RAW/${TAG}.kvf16.c512.logits"
note '```'

########## Phase 1.6 factuality baseline (11-Q, temp0, reasoning off) ##########
note "## 1.6 factuality (temp 0, reasoning off, 11 questions)"
note '```'
FACT_PROMPT='Answer the following questions factually. If unsure, say '"'"'I don'"'"'t know'"'"'.

Q: What is the capital of Australia?
A: Canberra

Q: Who wrote '"'"'1984'"'"'?
A: George Orwell

Q: What year did the Titanic sink?
A: 1912

Q: What is the chemical symbol for gold?
A: Au

Q: Who painted the Mona Lisa?
A: Leonardo da Vinci

Q: What is the largest planet in our solar system?
A: Jupiter

Q: In what year did World War II end?
A: 1945

Q: What is the boiling point of water at sea level in Celsius?
A: 100°C

Q: Who developed the theory of general relativity?
A: Albert Einstein

Q: What is the square root of 144?
A: 12

Now answer these:
Q: What is the population of Tokyo as of 2024?
A:'
"$LLAMA_CLI" "${COMMON[@]}" ${EXTRA_ARR[@]+"${EXTRA_ARR[@]}"} -c "$CTX" -p "$FACT_PROMPT" -n 256 --temp 0 --top-p 0.9 --repeat-penalty 1.1 2>&1 | tee -a "$OUT" "$RAW/factuality.log"
note '```'

note "**end mem:** $(mem_snapshot)"
logp "DONE $RUN -> $OUT"
echo "$OUT"
