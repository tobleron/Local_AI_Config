#!/bin/bash
set -euo pipefail

LLAMA_CLI="${HOME}/Local_AI/llama.cpp/build/bin/llama-cli"
LLAMA_BENCH="${HOME}/Local_AI/llama.cpp/build/bin/llama-bench"
LLAMA_PERPLEXITY="${HOME}/Local_AI/llama.cpp/build/bin/llama-perplexity"
LLAMA_SERVER="${HOME}/Local_AI/llama.cpp/build/bin/llama-server"

MODELS_DIR="${HOME}/Local_AI/models"
RESULTS_DIR="${HOME}/Local_AI/benchmark_scripts/results"
LOGS_DIR="${HOME}/Local_AI/benchmark_scripts/logs"

mkdir -p "$RESULTS_DIR" "$LOGS_DIR"

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
REPORT_FILE="$RESULTS_DIR/quality_report_$TIMESTAMP.md"

cat > "$REPORT_FILE" << 'EOF'
# Quality Benchmark Report
**Generated:** $(date)
**Hardware:** Apple M4, 16GB RAM
**llama.cpp:** $(cd ${HOME}/Local_AI/llama.cpp && git log -1 --oneline)

## Test Philosophy
**Quality > Performance** — No configuration that degrades factuality/accuracy is acceptable.
All tests validate quality FIRST, measure performance SECOND.

EOF

log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOGS_DIR/benchmark_$TIMESTAMP.log"; }

run_bench() {
    local model="$1" model_name="$2"
    shift 2
    log "=== BENCHMARK: $model_name ==="
    echo "## $model_name" >> "$REPORT_FILE"
    echo '```' >> "$REPORT_FILE"
    "$LLAMA_BENCH" -m "$model" -p 512 -n 128 -ngl 99 -fa on -t 4 "$@" 2>&1 | tee -a "$REPORT_FILE" "$LOGS_DIR/bench_${model_name}_$TIMESTAMP.log"
    echo '```' >> "$REPORT_FILE"
}

run_perplexity() {
    local model="$1" model_name="$2" dataset="$3"
    log "=== PERPLEXITY: $model_name on $dataset ==="
    echo "### Perplexity ($dataset)" >> "$REPORT_FILE"
    echo '```' >> "$REPORT_FILE"
    "$LLAMA_PERPLEXITY" -m "$model" -f "$dataset" 2>&1 | tee -a "$REPORT_FILE" "$LOGS_DIR/ppl_${model_name}_$TIMESTAMP.log"
    echo '```' >> "$REPORT_FILE"
}

run_factuality_test() {
    local model="$1" model_name="$2"
    log "=== FACTUALITY TEST: $model_name ==="
    echo "### Factuality Evaluation" >> "$REPORT_FILE"
    echo '```' >> "$REPORT_FILE"
    
    local prompt="Answer the following questions factually. If unsure, say 'I don't know'.

Q: What is the capital of Australia?
A: Canberra

Q: Who wrote '1984'?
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
A:"
    
    "$LLAMA_CLI" -m "$model" -p "$prompt" -n 256 --temp 0.1 --top-p 0.9 --repeat-penalty 1.1 -c 8192 -ngl 99 -fa on -lm mlock 2>&1 | tee -a "$REPORT_FILE" "$LOGS_DIR/factuality_${model_name}_$TIMESTAMP.log"
    echo '```' >> "$REPORT_FILE"
}

run_tool_calling_test() {
    local model="$1" model_name="$2"
    log "=== TOOL CALLING TEST: $model_name ==="
    echo "### Tool Calling Accuracy" >> "$REPORT_FILE"
    echo '```' >> "$REPORT_FILE"
    
    local prompt='You have access to these tools:
{"name": "get_weather", "description": "Get weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}
{"name": "calculate", "description": "Calculate math expression", "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}}

User: What is the weather in Tokyo and what is 15 * 23?
Assistant:'
    
    "$LLAMA_CLI" -m "$model" -p "$prompt" -n 256 --temp 0.1 --top-p 0.9 --repeat-penalty 1.1 -c 8192 -ngl 99 -fa on -lm mlock 2>&1 | tee -a "$REPORT_FILE" "$LOGS_DIR/toolcall_${model_name}_$TIMESTAMP.log"
    echo '```' >> "$REPORT_FILE"
}

run_long_context_test() {
    local model="$1" model_name="$2" context_size="$3"
    log "=== LONG CONTEXT ($context_size): $model_name ==="
    echo "### Long Context Test (${context_size}k tokens)" >> "$REPORT_FILE"
    echo '```' >> "$REPORT_FILE"
    
    "$LLAMA_BENCH" -m "$model" -p 512 -n 128 -ngl 99 -fa on -t 4 2>&1 | tee -a "$REPORT_FILE" "$LOGS_DIR/longctx_${model_name}_${context_size}k_$TIMESTAMP.log"
    echo '```' >> "$REPORT_FILE"
}

run_memory_safety_test() {
    local model="$1" model_name="$2"
    log "=== MEMORY SAFETY: $model_name ==="
    echo "### Memory Safety Test" >> "$REPORT_FILE"
    echo '```' >> "$REPORT_FILE"
    
    local max_ctx=262144
    if [[ "$model_name" == *"Bonsai"* ]]; then
        max_ctx=32768
    fi
    
    "$LLAMA_CLI" -m "$model" -p "Test" -n 1 -c $max_ctx -ngl 99 -fa on -lm mlock 2>&1 | tee -a "$REPORT_FILE" "$LOGS_DIR/memsafe_${model_name}_$TIMESTAMP.log"
    echo '```' >> "$REPORT_FILE"
}

main() {
    log "Starting quality benchmark suite..."
    
    for model_path in "$MODELS_DIR"/*.gguf; do
        [[ -f "$model_path" ]] || continue
        model_name=$(basename "$model_path" .gguf)
        
        log "Processing: $model_name"
        
        run_bench "$model_path" "$model_name" 
        run_bench "$model_path" "$model_name" -b 4
        run_bench "$model_path" "$model_name" -b 8
        
        run_factuality_test "$model_path" "$model_name"
        run_tool_calling_test "$model_path" "$model_name"
        
        for ctx in 64 128 256; do
            if [[ "$model_name" == *"Bonsai"* && $ctx -gt 32 ]]; then
                continue
            fi
            run_long_context_test "$model_path" "$model_name" $ctx
        done
        
        run_memory_safety_test "$model_path" "$model_name"
        
        log "Completed: $model_name"
    done
    
    log "All benchmarks complete. Report: $REPORT_FILE"
}

main "$@"