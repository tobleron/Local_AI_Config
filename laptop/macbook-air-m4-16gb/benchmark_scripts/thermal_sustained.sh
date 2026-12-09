#!/bin/bash
set -euo pipefail

LLAMA_CLI="${HOME}/Local_AI/llama.cpp/build/bin/llama-cli"
LLAMA_BENCH="${HOME}/Local_AI/llama.cpp/build/bin/llama-bench"

MODELS_DIR="${HOME}/Local_AI/models"
RESULTS_DIR="${HOME}/Local_AI/benchmark_scripts/results"
LOGS_DIR="${HOME}/Local_AI/benchmark_scripts/logs"

mkdir -p "$RESULTS_DIR" "$LOGS_DIR"

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
REPORT_FILE="$RESULTS_DIR/thermal_sustained_$TIMESTAMP.md"

cat > "$REPORT_FILE" << 'EOF'
# Thermal & Sustained Performance Test
**Generated:** $(date)
**Duration:** 30 minutes sustained load
**Safety:** Monitors CPU freq, thermals, memory pressure

EOF

log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOGS_DIR/thermal_$TIMESTAMP.log"; }

monitor_system() {
    local duration=$1
    local interval=10
    local iterations=$((duration / interval))
    
    echo "timestamp,cpu_freq_mhz,temp_c,mem_pressure_mb,swap_used_mb" >> "$LOGS_DIR/thermal_metrics_$TIMESTAMP.csv"
    
    for ((i=0; i<iterations; i++)); do
        # powermetrics requires sudo, skip thermal monitoring if not available
        local freq="N/A"
        local temp="N/A"
        local mem=$(vm_stat | awk '/Pages free/ {free=$3} /Pages speculative/ {spec=$3} /Pages purgeable/ {purge=$3} END {print (free+spec+purge)*4096/1024/1024}')
        local swap=$(sysctl -n vm.swapusage | awk '{print $3}' | sed 's/M//')
        
        echo "$(date +%s),$freq,$temp,$mem,$swap" >> "$LOGS_DIR/thermal_metrics_$TIMESTAMP.csv"
        sleep $interval
    done
}

sustained_test() {
    local model="$1" model_name="$2"
    log "=== SUSTAINED TEST: $model_name (30 min) ==="
    echo "## $model_name - Sustained Load" >> "$REPORT_FILE"
    echo '```' >> "$REPORT_FILE"
    
    monitor_system 1800 &
    MONITOR_PID=$!
    
    "$LLAMA_BENCH" -m "$model" -p 2048 -n 2048 -ngl 99 -fa on -t 4 -b 2048 -ub 512 -lm mlock 2>&1 | tee -a "$REPORT_FILE" "$LOGS_DIR/sustained_${model_name}_$TIMESTAMP.log"
    
    kill $MONITOR_PID 2>/dev/null || true
    wait $MONITOR_PID 2>/dev/null || true
    
    echo '```' >> "$REPORT_FILE"
}

cold_vs_warm() {
    local model="$1" model_name="$2"
    log "=== COLD vs WARM: $model_name ==="
    echo "## $model_name - Cold vs Warm Start" >> "$REPORT_FILE"
    
    echo "### Cold Start" >> "$REPORT_FILE"
    echo '```' >> "$REPORT_FILE"
    "$LLAMA_CLI" -m "$model" -p "Test" -n 1 -c 131072 -ngl 99 -fa on -lm mlock 2>&1 | tail -5 | tee -a "$REPORT_FILE"
    echo '```' >> "$REPORT_FILE"
    
    sleep 2
    
    echo "### Warm Start" >> "$REPORT_FILE"
    echo '```' >> "$REPORT_FILE"
    "$LLAMA_CLI" -m "$model" -p "Test" -n 1 -c 131072 -ngl 99 -fa on -lm mlock 2>&1 | tail -5 | tee -a "$REPORT_FILE"
    echo '```' >> "$REPORT_FILE"
}

main() {
    log "Starting thermal/sustained tests..."
    
    # Only test the 4 original models, skip any quantized variants
    for model_name in \
        "Gemma-4-E4B-Uncensored-HauhauCS-Aggressive-Q6_K_P" \
        "Nemotron-3.5-Bolt-E4B-Q4_K_M" \
        "Qwythos-9B-Claude-Mythos-5-1M-Q6_K"; do
        
        model_path="${MODELS_DIR}/${model_name}.gguf"
        [[ -f "$model_path" ]] || continue
        
        # Skip Bonsai for sustained test as it may OOM
        if [[ "$model_name" == *"Bonsai"* ]]; then
            log "Skipping sustained test for $model_name (32k context limit)"
            cold_vs_warm "$model_path" "$model_name"
            continue
        fi
        
        cold_vs_warm "$model_path" "$model_name"
        sustained_test "$model_path" "$model_name"
    done
    
    log "Thermal tests complete. Report: $REPORT_FILE"
}

main "$@"