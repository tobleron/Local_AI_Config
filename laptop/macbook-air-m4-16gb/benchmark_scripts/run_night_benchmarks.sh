#!/bin/bash
# run_night_benchmarks.sh [PHASE] — resumable, ordered remaining llama.cpp 128k tests (Apple M4/16GB)
# PHASES: A B C D E F G K L H I J  | "all". Re-run safe; appends timestamped logs. Re-runs hardware gate first.
set -uo pipefail
ROOT=${HOME}/Local_AI
B=$ROOT/llama.cpp/build/bin
PRISM=$ROOT/llama.cpp-prism/build/bin
WIKI=$ROOT/benchmark_scripts/data/wikitext-2.txt
RES=$ROOT/benchmark_scripts/results/llamacpp-128k
LOGS=$ROOT/benchmark_scripts/logs/llamacpp-128k
PROG=$LOGS/progress.log
mkdir -p "$RES" "$LOGS"
PHASE="${1:-all}"
CTX="${CTX:-131072}"
CHUNKS="${CHUNKS:-96}"
KVK="${KVK:-q8_0}"; KVV="${KVV:-q8_0}"
say(){ echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$PROG"; }
CORE=(-ngl 99 -fa on -t 4 -lm mlock -ctk "$KVK" -ctv "$KVV")

MODELS=(
 "granite-4.0-350m-UD-Q8_K_XL|$ROOT/models/granite-4.0-350m-UD-Q8_K_XL.gguf|131072"
 "granite-4.0-h-micro-UD-Q8_K_XL|$ROOT/models/granite-4.0-h-micro-UD-Q8_K_XL.gguf|131072"
 "Holo-3.1-4B.Q6_K|$ROOT/models/Holo-3.1-4B.Q6_K.gguf|131072"
 "LFM2.5-8B-A1B-Q4_K_M|$ROOT/models/LFM2.5-8B-A1B-Hermes-Abliterated-v3-G-TAP-v3-Q4_K_M.gguf|128000"
 "Gemma-4-E4B|$ROOT/models/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive-Q6_K_P.gguf|131072"
 "Nemotron-3.5-Bolt-E4B-Q4_K_M|$ROOT/models/Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf|65536"
 "Qwythos-9B-Q6_K|$ROOT/models/Qwythos-9B-Claude-Mythos-5-1M-Q6_K.gguf|131072"
)

want(){ [ "$PHASE" = all ] || [ "$PHASE" = "$1" ]; }

bash "$ROOT/benchmark_scripts/hardware_safety_check.sh" >/dev/null 2>&1 && say "hwcheck PASS" || say "hwcheck WARN (see known pre-existing)"

ppl(){ # model ctx tag outfile [extra...]
  local m="$1" c="$2" tag="$3" out="$4"; shift 4
  "$B/llama-perplexity" -m "$m" -ngl 99 -fa on -t 4 -lm mlock -ctk "$KVK" -ctv "$KVV" -c "$c" -f "$WIKI" --chunks "$CHUNKS" "$@" 2>&1 | grep -E "Final estimate" | tee -a "$out"
}

if want A; then say "BATCH A accuracy@higher-ctx"
  for spec in "${MODELS[@]}"; do IFS='|' read -r tag m nc <<< "$spec"; [ -f "$m" ] || { say "skip $tag (no weights)"; continue; }
    o="$LOGS/${tag}_nightA.log"; : > "$o"
    say "A $tag PPL@c$nc";      ppl "$m" "$nc" "$tag" "$o" >>"$o" 2>&1 || true
  done
fi

if want B; then say "BATCH B Nemotron RoPE@128k"
  m=$ROOT/models/Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf; o=$LOGS/Nemotron_nightB.log; : > "$o"
  for rs in none linear yarn; do say "B rope=$rs"; ppl "$m" 131072 Nemotron "$o" --rope-scaling "$rs" ${rs/none/} 2>/dev/null || true; done
  # native-64k reference
  say "B native-64k ref"; ppl "$m" 65536 Nemotron "$o" || true
fi

if want C; then say "BATCH C LFM@128000 + -ncmoe"
  m=$ROOT/models/LFM2.5-8B-A1B-Hermes-Abliterated-v3-G-TAP-v3-Q4_K_M.gguf; o=$LOGS/LFM_nightC.log; : > "$o"
  say "C PPL@128000"; ppl "$m" 128000 LFM "$o" || true
  say "C speed -ncmoe"; "$B/llama-bench" -m "$m" -ngl 99 -fa on -t 4 -lm mlock -ctk "$KVK" -ctv "$KVV" -p 512 -n 128 -r 3 -ncmoe 1 2>/dev/null | grep -E "pp512|tg128" || true
fi

if want D; then say "BATCH D Qwythos@256k safe"
  m=$ROOT/models/Qwythos-9B-Claude-Mythos-5-1M-Q6_K.gguf; o=$LOGS/Qwythos_nightD.log; : > "$o"
  say "D PPL@c262144 q8KV mmap"; "$B/llama-perplexity" -m "$m" -ngl 99 -fa on -t 4 -lm mmap -ctk "$KVK" -ctv "$KVV" -c 262144 -f "$WIKI" --chunks "$CHUNKS" 2>&1 | grep -E "Final estimate|OOM|error" || true
  say "D mem@262144"; "$B/llama-cli" -m "$m" -ngl 99 -fa on -t 4 -lm mmap -ctk "$KVK" -ctv "$KVV" --reasoning off -c 262144 -p Test -n 1 --no-warmup -v 2>&1 | grep -E "KV buffer size|n_ctx |OOM|error" || true
fi

if want E; then say "BATCH E rigorous NIH 7-depth @ctx thinking-off bestKV"
  say "E use needle_haystack.sh (fixed) per model@native ctx; see command"
  echo "  bash $ROOT/benchmark_scripts/needle_haystack.sh   # now --reasoning off + no _Q skip + fills ctx"
fi

if want F; then say "BATCH F llama-passkey @ctx"
  for spec in "${MODELS[@]}"; do IFS='|' read -r tag m nc <<< "$spec"; [ -f "$m" ] || continue
    say "F $tag passkey"; "$B/llama-passkey" -m "$m" -ngl 99 -fa on -t 4 -lm mlock -ctk "$KVK" -ctv "$KVV" -c "$nc" --reasoning off 2>&1 | tail -4 || true
  done
fi

if want G; then say "BATCH G full KLD@c512 q8_0/q4_0 vs saved f16 baseline"
  say "G reuse saved *.kvf16.c512.logits baselines; run llama-perplexity --kl-divergence --kl-divergence-base ...; NOTE chunks must match baseline"
fi

if want K; then say "BATCH K fit-params + ncmoe + tb + repack + kvo"
  say "K llama-fit-params"; "$B/llama-fit-params" --help >/dev/null 2>&1 && echo "available"
fi

if want L; then say "BATCH L -r5 clean re-run + final regression"
  say "L re-run winning configs -r5; then run_quality_benchmarks smoke"
fi

if want H; then say "BATCH H lm-eval (night)"; echo "  bash $ROOT/benchmark_scripts/run_intelligence_benchmarks_lm_eval.sh"; fi
if want I; then say "BATCH I DROPPED by user (thermal removed)"; fi
if want J; then say "BATCH J speculative/lookup (night)"; echo "  llama-lookup / llama-speculative output-equality"; fi

say "night done phase=$PHASE"
