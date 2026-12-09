#!/bin/bash
set -euo pipefail

# Intelligence Benchmarks using lm-eval-harness + llama-server
# Runs: MMLU, HumanEval, GSM8K, BBH, GPQA, ARC

LLAMA_SERVER="${HOME}/Local_AI/llama.cpp/build/bin/llama-server"
MODELS_DIR="${HOME}/Local_AI/models"
RESULTS_DIR="${HOME}/Local_AI/benchmark_scripts/results"
LOGS_DIR="${HOME}/Local_AI/benchmark_scripts/logs"
DATA_DIR="${HOME}/Local_AI/benchmark_scripts/data"

mkdir -p "$RESULTS_DIR" "$LOGS_DIR" "$DATA_DIR"

# Set cache directory for lm-eval
export LM_EVAL_CACHE_DIR="$DATA_DIR"

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
REPORT_FILE="$RESULTS_DIR/intelligence_benchmarks_$TIMESTAMP.md"

cat > "$REPORT_FILE" << 'EOF'
# Intelligence Benchmarks Report (lm-eval-harness)
**Generated:** $(date)
**Hardware:** Apple M4, 16GB RAM
**llama.cpp:** $(cd ${HOME}/Local_AI/llama.cpp && git log -1 --oneline)

## Test Suite
- **MMLU** (5-shot): Multi-task language understanding (57 subjects)
- **HumanEval** (0-shot): Code generation (164 problems)
- **GSM8K** (5-shot): Grade-school math reasoning (2,600 problems)
- **BBH** (3-shot): Big-Bench Hard (23 tasks)
- **GPQA** (0-shot): Graduate-level science QA
- **ARC** (25-shot): Abstract reasoning (Easy + Challenge)

EOF

log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOGS_DIR/intel_$TIMESTAMP.log"; }

run_benchmarks() {
    local model="$1" model_name="$2"
    log "=== Starting benchmarks for: $model_name ==="
    echo "## $model_name" >> "$REPORT_FILE"
    
    # Start llama-server in background
    local port=8084
    local server_log="$LOGS_DIR/server_${model_name}_$TIMESTAMP.log"
    
    log "Starting llama-server on port $port..."
    "$LLAMA_SERVER" \
        -m "$model" \
        -c 131072 \
        -ngl 99 \
        -fa on \
        -ctk q8_0 \
        -ctv q8_0 \
        -lm mmap+mlock \
        --reasoning off \
        --port $port \
        --host 127.0.0.1 \
        > "$server_log" 2>&1 &
    local server_pid=$!
    
    # Wait for server to be ready
    local retries=60
    while [[ $retries -gt 0 ]]; do
        if curl -s "http://127.0.0.1:$port/health" > /dev/null 2>&1; then
            log "Server ready"
            break
        fi
        sleep 2
        ((retries--))
    done
    
    if [[ $retries -eq 0 ]]; then
        log "ERROR: Server failed to start"
        kill $server_pid 2>/dev/null || true
        return 1
    fi
    
    # Run benchmarks
    for task in "mmlu" "humaneval" "gsm8k" "bbh" "gpqa" "arc_easy,arc_challenge"; do
        local task_name=$(echo "$task" | sed 's/,/-/g')
        log "Running $task_name on $model_name..."
        echo "### $task_name" >> "$REPORT_FILE"
        echo '```' >> "$REPORT_FILE"
        
        lm_eval run \
            --model local-chat-completions \
            --model_args "base_url=http://127.0.0.1:$port/v1,model=$model_name" \
            --tasks "$task" \
            --num_fewshot 5 \
            --batch_size 1 \
            --output_path "$RESULTS_DIR/${task_name}_${model_name}_$TIMESTAMP.json" \
            2>&1 | tee -a "$REPORT_FILE" "$LOGS_DIR/${task_name}_${model_name}_$TIMESTAMP.log"
        
        echo '```' >> "$REPORT_FILE"
    done
    
    # Stop server
    log "Stopping server..."
    kill $server_pid 2>/dev/null || true
    wait $server_pid 2>/dev/null || true
    
    log "Completed: $model_name"
}

main() {
    log "Starting intelligence benchmarks with lm-eval-harness..."
    
    for model_path in "$MODELS_DIR"/*.gguf; do
        [[ -f "$model_path" ]] || continue
        model_name=$(basename "$model_path" .gguf)
        [[ "$model_name" == *"Bonsai"* ]] && { log "Skipping $model_name (unsupported)"; continue; }
        [[ "$model_name" == *_Q*_* ]] && continue
        
        run_benchmarks "$model_path" "$model_name"
    done
    
    log "All intelligence benchmarks complete. Report: $REPORT_FILE"
}

main "$@"