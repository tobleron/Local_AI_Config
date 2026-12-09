#!/bin/bash
# kv_fa_threads.sh MODEL TAG CTX OUTFILE — KV(3) + FA + threads, no 128k-prefill-at-depth for KV
set -uo pipefail
B=${HOME}/Local_AI/llama.cpp/build/bin
WIKI=${HOME}/Local_AI/benchmark_scripts/data/wikitext-2.txt
M="$1"; TAG="$2"; CTX="${3:-131072}"; OUT="$4"; CHUNKS="${CHUNKS:-32}"
CORE=(-m "$M" -ngl 99 -t 4 -lm mlock)
: > "$OUT"
echo "# $TAG — KV/FA/threads (ctx=$CTX, PPL@c512 chunks=$CHUNKS) $(date)" >> "$OUT"

echo "" >> "$OUT"; echo "## KV-quant (fa on, f16 baseline; speed@short + PPL@c512; @d once f16)" >> "$OUT"
echo "| KV-K | KV-V | pp512 | tg128 | PPL@c512 |" >> "$OUT"; echo "|---|---|---|---|---|" >> "$OUT"
for kv in "f16 f16" "q8_0 q8_0" "q4_0 q4_0"; do
  K=${kv%% *}; V=${kv##* }
  SPD=$($B/llama-bench "${CORE[@]}" -fa on -ctk $K -ctv $V -p 512 -n 128 -r 3 2>/dev/null | grep -E "pp512|tg128")
  PP=$(echo "$SPD" | grep pp512 | awk -F'|' '{print $(NF-1)}' | grep -oE '[0-9]+\.[0-9]+' | head -1)
  TG=$(echo "$SPD" | grep tg128 | awk -F'|' '{print $(NF-1)}' | grep -oE '[0-9]+\.[0-9]+' | head -1)
  PPL=$($B/llama-perplexity "${CORE[@]}" -fa on -ctk $K -ctv $V -c 512 -f "$WIKI" --chunks "$CHUNKS" 2>&1 | grep "Final estimate" | sed -E 's/.*PPL = ([0-9.]+).*/\1/')
  echo "| $K | $V | ${PP:-NA} | ${TG:-NA} | ${PPL:-NA} |" >> "$OUT"
done

echo "" >> "$OUT"; echo "## Flash-attention on/off (f16 KV)" >> "$OUT"
extract(){ echo "$1"|grep "$2"|awk -F'|' '{print $(NF-1)}'|grep -oE '[0-9]+\.[0-9]+'|head -1; }
S_ON=$($B/llama-bench "${CORE[@]}" -fa on  -ctk f16 -ctv f16 -p 512 -n 128 -r 3 2>/dev/null | grep -E "pp512|tg128")
S_OFF=$($B/llama-bench "${CORE[@]}" -fa off -ctk f16 -ctv f16 -p 512 -n 128 -r 3 2>/dev/null | grep -E "pp512|tg128")
PPON=$($B/llama-perplexity "${CORE[@]}" -fa on  -ctk f16 -ctv f16 -c 512 -f "$WIKI" --chunks "$CHUNKS" 2>&1 | grep "Final estimate"|sed -E 's/.*PPL = ([0-9.]+).*/\1/')
PPOFF=$($B/llama-perplexity "${CORE[@]}" -fa off -ctk f16 -ctv f16 -c 512 -f "$WIKI" --chunks "$CHUNKS" 2>&1 | grep "Final estimate"|sed -E 's/.*PPL = ([0-9.]+).*/\1/')
echo "- fa on : pp=$(extract "$S_ON" pp512) tg=$(extract "$S_ON" tg128) PPL=$PPON" >> "$OUT"
echo "- fa off: pp=$(extract "$S_OFF" pp512) tg=$(extract "$S_OFF" tg128) PPL=${PPOFF:-NA}" >> "$OUT"

echo "" >> "$OUT"; echo "## Threads (fa on, f16 KV, short ctx, pp512/tg128)" >> "$OUT"
$B/llama-bench "${CORE[@]}" -fa on -ctk f16 -ctv f16 -t 1,2,4,6,8,10 -p 512 -n 128 -r 3 2>/dev/null | grep -E "pp512|tg128" | awk -F'|' '{print "t="$7, $(NF-1)}' >> "$OUT" || true
# rebuild threads table properly
echo "" >> "$OUT"
$B/llama-bench -m "$M" -ngl 99 -lm mlock -fa on -ctk f16 -ctv f16 -t 1,2,4,6,8,10 -p 512 -n 128 -r 3 2>/dev/null | grep -E "pp512|tg128" >> "$OUT"
echo "" >> "$OUT"; echo "**mem:** $(sysctl -n vm.swapusage)" >> "$OUT"
echo done
