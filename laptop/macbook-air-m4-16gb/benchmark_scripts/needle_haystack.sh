#!/bin/bash
set -euo pipefail

LLAMA_CLI="${HOME}/Local_AI/llama.cpp/build/bin/llama-cli"

MODELS_DIR="${HOME}/Local_AI/models"
RESULTS_DIR="${HOME}/Local_AI/benchmark_scripts/results"
LOGS_DIR="${HOME}/Local_AI/benchmark_scripts/logs"

mkdir -p "$RESULTS_DIR" "$LOGS_DIR"

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
REPORT_FILE="$RESULTS_DIR/needle_haystack_$TIMESTAMP.md"

cat > "$REPORT_FILE" << 'EOF'
# Needle in Haystack - Long Context Retrieval Accuracy
**Generated:** $(date)
**Test:** Embed specific facts at various depths, measure retrieval accuracy

EOF

log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOGS_DIR/needle_$TIMESTAMP.log"; }

# generate_filler N -> N random words (~1 token each); harmless noise around the needle
generate_filler() {
    local n="$1"
    python3 -c "
import random
random.seed($n + 13)
words = ['the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'from', 'up', 'about', 'into', 'through', 'during', 'before', 'after', 'above', 'below', 'between', 'among', 'this', 'that', 'these', 'those', 'is', 'was', 'were', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might', 'must', 'can', 'shall', 'it', 'he', 'she', 'they', 'we', 'you', 'i', 'my', 'your', 'his', 'her', 'its', 'our', 'their', 'which', 'when', 'where', 'who', 'what', 'all', 'each', 'some', 'more', 'other', 'than', 'then', 'now', 'also', 'so', 'if', 'not', 'no', 'one', 'two', 'time', 'way', 'people', 'make', 'see', 'know', 'take', 'come', 'think', 'look', 'want', 'give', 'use', 'find', 'tell', 'ask', 'work', 'seem', 'feel', 'try', 'leave', 'call', 'keep', 'put', 'mean', 'say', 'said', 'set', 'get', 'let']
print(' '.join(random.choices(words, k=$n)))
"
}

run_needle_test() {
    local model="$1" model_name="$2" context_k=$3
    local needle="The magic number is 4291. Remember this number: 4291."
    local question="The magic number is"
    
    log "Needle test: $model_name @ ${context_k}k context"
    echo "## $model_name @ ${context_k}k" >> "$REPORT_FILE"
    
    for depth in 0 25 50 75 90 95 99; do
        echo "### Depth: ${depth}%" >> "$REPORT_FILE"
        echo '```' >> "$REPORT_FILE"
        
        # proper needle placement at `depth`% of the haystack; total ~ctx-128 tokens (no overshoot)
        local target=$((context_k * 1024)); local margin=128; local hay=$((target - margin))
        local k=$((hay * depth / 100)); local rest=$((hay - k))
        local before=$(generate_filler $k); local after=$(generate_filler $rest)
        local prompt="${before}\n\n${needle}\n\n${after}\n\n${question}"
        
        # Write prompt to temp file to avoid command line length limits
        local prompt_file=$(mktemp)
        printf "%b" "$prompt" > "$prompt_file"
        
        local outfile=$(mktemp)
        "$LLAMA_CLI" -m "$model" -f "$prompt_file" -n 32 --temp 0 --top-p 1 --repeat-penalty 1.0 --reasoning off -c $((context_k * 1024)) -ngl 99 -fa on -lm mlock >"$outfile" 2>&1
        local output=$(grep -vE "Loading|build|model|ftype|modalities|available|/exit|/regen|/clear|/read|/glob|Prompt:|Exiting|^>|^$" "$outfile" | tail -n 4)
        rm -f "$outfile"
        
        rm -f "$prompt_file"
        
        local found="NO"
        [[ "$output" == *"4291"* ]] && found="YES"
        
        echo "Depth: ${depth}% | Found: $found | Output: $output" | tee -a "$REPORT_FILE"
        echo '```' >> "$REPORT_FILE"
    done
}

main() {
    log "Starting needle-in-haystack tests..."
    
    for model_path in "$MODELS_DIR"/*.gguf; do
        [[ -f "$model_path" ]] || continue
        model_name=$(basename "$model_path" .gguf)
        
        # NOTE: do NOT skip quantized models - every model here ships quantized GGUF
        
        for ctx in 64 128 256; do
            if [[ "$model_name" == *"Bonsai"* && $ctx -gt 32 ]]; then
                continue
            fi
            run_needle_test "$model_path" "$model_name" $ctx
        done
    done
    
    log "Needle tests complete. Report: $REPORT_FILE"
}

main "$@"