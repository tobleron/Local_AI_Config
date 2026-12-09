#!/bin/bash
set -euo pipefail

# Hardware Safety Validation
# Run BEFORE any benchmark to ensure system stability

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

check() {
    local name="$1"
    local cmd="$2"
    
    echo -ne "Checking $name... "
    if eval "$cmd" >/dev/null 2>&1; then
        echo -e "${GREEN}✓ PASS${NC}"
        return 0
    else
        echo -e "${RED}✗ FAIL${NC}"
        return 1
    fi
}

check_value() {
    local name="$1"
    local cmd="$2"
    local min="$3"
    local max="$4"
    
    local val=$(eval "$cmd" 2>/dev/null || echo "0")
    echo -ne "Checking $name ($val)... "
    if awk -v v="$val" -v mn="$min" -v mx="$max" 'BEGIN {exit !(v >= mn && v <= mx)}'; then
        echo -e "${GREEN}✓ PASS${NC}"
        return 0
    else
        echo -e "${RED}✗ FAIL (expected $min-$max)${NC}"
        return 1
    fi
}

echo "╔══════════════════════════════════════════════════════════════════════╗"
echo "║           HARDWARE SAFETY VALIDATION - Apple M4 (16GB)              ║"
echo "╚══════════════════════════════════════════════════════════════════════╝"
echo

FAILS=0

# System checks
check "macOS version" "sw_vers -productVersion | grep -E '^(1[45]|2[0-9])\.'" || ((FAILS++))
check "Apple Silicon" "sysctl -n machdep.cpu.brand_string | grep -i apple" || ((FAILS++))
check "Memory >= 16GB" "sysctl -n hw.memsize | awk '\$1 >= 16*1024*1024*1024'" || ((FAILS++))

# Available memory - macOS caches aggressively, purgeable memory is reclaimable
PAGE_SIZE=$(sysctl -n hw.pagesize 2>/dev/null || echo 16384)
AVAIL_MEM=$(vm_stat | awk -v ps="$PAGE_SIZE" '/Pages free/ {free=$3} /Pages speculative/ {spec=$3} /Pages purgeable/ {purge=$3} END {print (free+spec+purge)*ps/1024/1024/1024}')
echo -ne "Checking Available RAM ($AVAIL_MEM GB)... "
if awk -v v="$AVAIL_MEM" 'BEGIN {exit !(v >= 0.5)}'; then
    echo -e "${YELLOW}⚠ LOW (macOS will purge cache as needed)${NC}"
else
    echo -e "${RED}✗ CRITICAL${NC}"
    ((FAILS++))
fi

# Swap check - parse correctly (used swap in MB)
SWAP_USED=$(sysctl -n vm.swapusage | awk '{print $9}' | sed 's/M//')
check_value "Swap used < 16000MB" "echo $SWAP_USED" 0 16000 || ((FAILS++))

# CPU thermal (powermetrics requires sudo; absence/non-sudo is non-fatal on macOS)
if command -v powermetrics >/dev/null 2>&1; then
    TEMP=$(sudo -n powermetrics --samplers smc -n 1 -i 1000 2>/dev/null | grep -i "cpu.*temperature" | head -1 | awk '{print $3}' | sed 's/°C//' || true)
    if [[ -z "$TEMP" ]]; then
        echo -e "${YELLOW}⚠ SKIP CPU temp check (powermetrics needs sudo / unavailable)${NC}"
    else
        check_value "CPU temp < 80°C" "echo $TEMP" 0 80 || ((FAILS++))
    fi
else
    echo -e "${YELLOW}⚠ SKIP CPU temp check (powermetrics not found)${NC}"
fi

# Metal support
check "Metal framework" "system_profiler SPDisplaysDataType 2>/dev/null | grep -i metal" || ((FAILS++))

# llama.cpp binary
check "llama-cli exists" "test -f ${HOME}/Local_AI/llama.cpp/build/bin/llama-cli" || ((FAILS++))
check "llama-cli runs" "${HOME}/Local_AI/llama.cpp/build/bin/llama-cli --version" || ((FAILS++))

# Models exist
for model in \
    "${HOME}/Local_AI/models/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive-Q6_K_P.gguf" \
    "${HOME}/Local_AI/models/Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf" \
    "${HOME}/Local_AI/models/Qwythos-9B-Claude-Mythos-5-1M-Q6_K.gguf"; do
    check "Model: $(basename "$model")" "test -f '$model'" || ((FAILS++))
done
# Bonsai (Prism fork, PQ2_0) is OPTIONAL: present -> verify; absent -> note, do not fail
BONSAI="${HOME}/Local_AI/models/Ternary-Bonsai-2-27B-Uncensored-Heretic-PQ2_0.gguf"
if [[ -f "$BONSAI" ]]; then
    check "Model: Ternary-Bonsai-2-27B-Uncensored-Heretic-PQ2_0.gguf" "test -f '$BONSAI'" || ((FAILS++))
    check "Prism llama-cli runs" "${HOME}/Local_AI/llama.cpp-prism/build/bin/llama-cli --version" || ((FAILS++))
else
    echo -e "${YELLOW}⚠ NOTE Ternary-Bonsai-2-27B PQ2_0 weights not on disk (optional; Prism fork ready)${NC}"
fi

# Directory structure
for dir in \
    "${HOME}/Local_AI/scripts" \
    "${HOME}/Local_AI/benchmark_scripts" \
    "${HOME}/Local_AI/docs" \
    "${HOME}/Local_AI/benchmark_scripts/results" \
    "${HOME}/Local_AI/benchmark_scripts/logs"; do
    check "Directory: $dir" "test -d '$dir'" || ((FAILS++))
done

echo
echo "╔══════════════════════════════════════════════════════════════════════╗"
if [[ $FAILS -eq 0 ]]; then
    echo -e "║  ${GREEN}ALL CHECKS PASSED - SYSTEM READY FOR BENCHMARKING${NC}              ║"
else
    echo -e "║  ${RED}$FAILS CHECK(S) FAILED - DO NOT RUN BENCHMARKS UNTIL RESOLVED${NC}    ║"
fi
echo "╚══════════════════════════════════════════════════════════════════════╝"

exit $FAILS