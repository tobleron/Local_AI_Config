#!/bin/bash
# quick_sweep.sh MODEL TAG CTX — compact Phase1 + Phase3(KV) + Phase2(threads) sweep for Apple M4/16GB
set -uo pipefail
B=${HOME}/Local_AI/llama.cpp/build/bin
WIKI=${HOME}/Local_AI/benchmark_scripts/data/wikitext-2.txt
RES=${HOME}/Local_AI/benchmark_scripts/results/llamacpp-128k
LOGS=${HOME}/Local_AI/benchmark_scripts/logs/llamacpp-128k
M="${1:?model}"; TAG="${2:?tag}"; CTX="${3:-131072}"
CHUNKS="${CHUNKS:-48}"
mkdir -p "$RES" "$LOGS"
TS=$(date +%Y%m%d_%H%M%S); RAW="$LOGS/${TAG}_sweep_$TS"; mkdir -p "$RAW"
OUT="$RES/${TAG}_sweep_$TS.md"
CORE=(-m "$M" -ngl 99 -fa on -t 4 -lm mlock)
say(){ echo "$*" | tee -a "$OUT"; }

FACT='Answer the following questions factually. If unsure, say '"'"'I don'"'"'t know'"'"'.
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

say "# Quick sweep — $TAG (ctx=$CTX, chunks=$CHUNKS, $(date))"
say ""

########## speed @short + @depth ##########
say "## speed@short (pp512/tg128, t=4, fa on, r5)"
"$B/llama-bench" "${CORE[@]}" -ctk f16 -ctv f16 -p 512 -n 128 -r 5 2>&1 | grep -E "pp512|tg128|model" | tee -a "$OUT" "$RAW/speed_short.log"
say ""
say "## speed@depth=$CTX (pp512/tg128@d$CTX, r1)"
"$B/llama-bench" "${CORE[@]}" -ctk f16 -ctv f16 -p 512 -n 128 -d "$CTX" -r 1 2>&1 | grep -E "pp512|tg128|model" | tee -a "$OUT" "$RAW/speed_depth.log"
say ""

########## KV-quant sweep ##########
say "## KV-cache quant sweep (fa on; speed@d$CTX r1 + PPL@c512 chunks=$CHUNKS + mem + factuality)"
say ""
say "| KV-K | KV-V | tg128@d${CTX} | pp512@d${CTX} | PPL@c512 | factuality-tail | KV-buf |"
say "|---|---|---|---|---|---|---|"
for kv in "f16 f16" "q8_0 q8_0" "q8_0 f16" "f16 q8_0" "q4_1 q4_1" "q4_0 q4_0" "iq4_nl iq4_nl" "q5_0 q5_1"; do
  set -- $kv; K="$1"; V="$2"
  KVB="-ctk $K -ctv $V"
  # speed at depth
  SPD=$("$B/llama-bench" "${CORE[@]}" $KVB -p 512 -n 128 -d "$CTX" -r 1 2>/dev/null | grep -E "pp512|tg128")
  TG=$(echo "$SPD" | grep tg128 | awk -F'|' '{print $(NF-1)}' | grep -oE '[0-9]+\.[0-9]+' | head -1)
  PP=$(echo "$SPD" | grep pp512 | awk -F'|' '{print $(NF-1)}' | grep -oE '[0-9]+\.[0-9]+' | head -1)
  # perplexity c512
  PPL=$("$B/llama-perplexity" "${CORE[@]}" $KVB -c 512 -f "$WIKI" --chunks "$CHUNKS" 2>&1 | grep "Final estimate" | sed -E 's/.*PPL = ([0-9.]+).*/\1/')
  # factuality tail
  FT=$("$B/llama-cli" "${CORE[@]}" $KVB --reasoning off -c "$CTX" -p "$FACT" -n 160 --temp 0 --top-p 0.9 --repeat-penalty 1.1 2>/dev/null | sed -n '/Now answer these/,$p' | grep -vE "Now answer these|Prompt:|Exiting|^>|^$" | head -1 | cut -c1-60)
  say "| $K | $V | ${TG:-NA} | ${PP:-NA} | ${PPL:-NA} | ${FT:-NA} | see logs |"
  echo "KV $K/$V TG=$TG PP=$PP PPL=$PPL" >> "$RAW/kv_sweep.log"
done
say ""

########## threads sweep ##########
say "## threads sweep (tg128/pp512, fa on, f16 KV, short ctx)"
"$B/llama-bench" "${CORE[@]}" -ctk f16 -ctv f16 -t 1,2,4,6,8,10 -p 512 -n 128 -r 3 2>&1 | grep -E "pp512|tg128|model" | tee -a "$OUT" "$RAW/threads.log"
say ""

########## flash-attention off comparison ##########
say "## flash-attention off vs on (f16 KV, speed + PPL smoke)"
say "- FA ON :"; "$B/llama-bench" -m "$M" -ngl 99 -lm mlock -fa on  -ctk f16 -ctv f16 -t 4 -p 512 -n 128 -d "$CTX" -r 1 2>/dev/null | grep -E "pp512|tg128"
say "- FA OFF:"; "$B/llama-bench" -m "$M" -ngl 99 -lm mlock -fa off -ctk f16 -ctv f16 -t 4 -p 512 -n 128 -d "$CTX" -r 1 2>/dev/null | grep -E "pp512|tg128" || say "  (fa off failed at depth — KV quant/mem or unsupported)"
say "- PPL fa on :"; "$B/llama-perplexity" "${CORE[@]}" -fa on  -ctk f16 -ctv f16 -c 512 -f "$WIKI" --chunks "$CHUNKS" 2>/dev/null | grep "Final estimate"
say "- PPL fa off:"; "$B/llama-perplexity" "${CORE[@]}" -fa off -ctk f16 -ctv f16 -c 512 -f "$WIKI" --chunks "$CHUNKS" 2>/dev/null | grep "Final estimate"

say ""
say "**mem:** $(sysctl -n vm.swapusage)"
echo "$OUT"
