#!/bin/bash
set -euo pipefail

# ═══════════════════════════════════════════════════════════════════════════════
#  LOCAL AI LAUNCHER — Apple M4 MacBook Air (16GB)
#  Quality-First • Hardware-Safe • Optimized
#  Menu features (registry profiles, verified loading, port guard, log viewer)
#  adapted from a Linux llama.cpp launcher on 2026-11-26.
# ═══════════════════════════════════════════════════════════════════════════════

SCRIPTS_DIR="${HOME}/Local_AI/scripts"
BENCH_DIR="${HOME}/Local_AI/benchmark_scripts"
DOCS_DIR="${HOME}/Local_AI/docs"
MODELS_DIR="${HOME}/Local_AI/models"
LLAMA_DIR="${HOME}/Local_AI/llama.cpp"
PRISM_DIR="${HOME}/Local_AI/llama.cpp-prism"
MLX_DIR="${HOME}/Local_AI/Spark-MLX-LLM"
LOG_DIR="$BENCH_DIR/logs"

# ── Colors ──
RED=$'\033[0;31m'
GREEN=$'\033[0;32m'
YELLOW=$'\033[1;33m'
BLUE=$'\033[0;34m'
CYAN=$'\033[0;36m'
MAGENTA=$'\033[0;35m'
WHITE=$'\033[1;37m'
DIM=$'\033[2m'
BOLD=$'\033[1m'
BG_GREEN=$'\033[42m'
FG_BLACK=$'\033[30m'
BG_RED=$'\033[41m'
NC=$'\033[0m'

# ═══════════════════════════════════════════════════════════════════════════════
#  UTILITIES — ported from a Linux llama.cpp launcher (adapted for macOS bash 3.2)
# ═══════════════════════════════════════════════════════════════════════════════

# Always restore the cursor if a progress HUD is interrupted (Ctrl+C).
trap 'tput cnorm 2>/dev/null || true' EXIT

fmt_bytes() {
    local b="${1:-0}"
    if [[ "$b" -ge 1073741824 ]] 2>/dev/null; then
        printf '%.1fG' "$(echo "scale=2; $b/1073741824" | bc 2>/dev/null || echo 0)"
    elif [[ "$b" -ge 1048576 ]] 2>/dev/null; then
        printf '%.0fM' "$((b / 1048576))"
    else
        printf '%sB' "$b"
    fi
}

fmt_duration() {
    local s="${1:-0}"
    if [[ "$s" -ge 60 ]] 2>/dev/null; then
        printf '%dm %02ds' "$((s / 60))" "$((s % 60))"
    else
        printf '%ds' "$s"
    fi
}

progress_bar() {
    local pct="$1" width="${2:-34}" color="${3:-$CYAN}" dim="${4:-$DIM}"
    [[ "$pct" -gt 100 ]] && pct=100
    local filled=$(( pct * width / 100 )) i
    printf "${color}["
    for ((i = 0; i < filled; i++)); do printf '█'; done
    printf "${dim}"
    for ((i = filled; i < width; i++)); do printf '░'; done
    printf "${color}]${NC}"
}

SPINNER_FRAMES=('⠋' '⠙' '⠹' '⠸' '⠼' '⠴' '⠦' '⠧' '⠇' '⠏')
spin_frame() {
    local frame="${1:-0}" msg="${2:-}"
    printf '\r\033[K  %s  %s' "${SPINNER_FRAMES[$((frame % 10))]}" "$msg"
}

# Model id from a genuinely READY server: /health 200 AND /v1/models with an id.
# A server still loading returns 503 on /health -> no id -> "loading" state.
api_model_id() {
    local port="${1:-8080}"
    curl -sf --max-time 2 "http://127.0.0.1:$port/health" 2>/dev/null | grep -q 'ok' || return 1
    curl -sf --max-time 2 "http://127.0.0.1:$port/v1/models" 2>/dev/null \
        | sed -n 's/.*"id"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -1
}

# ── Model info arrays ──
# Registry in the style of a Linux menu launcher (name|script|log|size|ctx|KV|
# temp|role|env|note). Kept as indexed arrays so this works on macOS bash 3.2.
MODEL_ENTRIES=(
    "Gemma-4-E4B-Q6_K_P|run_gemma4_q6k.sh|gemma4_q6k.log|5.8G|128k|q8_0|0.15|Chat / Reasoning||General chat and reasoning - fast and reliable"
    "Nemotron-3.5-Bolt-E4B-Q4_K_M|run_nemotron_bolt_q4km.sh|nemotron_bolt_q4km.log|5.8G|64k|q8_0|0.10|Coding / Tools||Coding, tools, structured output"
    "FLUX.3-Image-Klein-Q6_K|run_flux3_klein.sh|flux_klein.log|4.6G|image|-|-|Image gen / edit ||sd.cpp Metal engine - loopback :7860, no pairing/OTP"
    "LFM2.5-8B-A1B-Hermes-GTAPv3|run_lfm8b_gtap.sh|lfm8b_gtap.log|5.2G|128k|q8_0|0.60|Fast agentic coding ⚡||Abliterated MoE ~1B active - measured ~80 tok/s, clean tool JSON"
    "Holo-3.1-4B-Q6_K|run_holo_3b1_4b_q6k.sh|holo_3b1_4b_q6k.log|3.8G|256k|q8_0|1.00|Chat / Vision / Agents||Qwen35 native 256k; mmproj not copied (text only)"
    "Granite-4.0-H-350M|run_granite_4_350m.sh|granite_4_350m.log|440M|1M|q8_0|0.60|Fast tiny / long ctx||Granite hybrid, 1M native; 4 attention layers"
    "Granite-4.0-H-Micro|run_granite_4_h_micro.sh|granite_4_h_micro.log|3.6G|256k|q8_0|0.60|Chat / Long ctx||3.2B hybrid; 1M native but OOMs, capped to 256k"
    "Spark-X2.6-4B-128K-Q8|run_spark_x26_4b_128k_q8.sh|spark_x26_4b_128k_q8.log|2.5G|128k|q8_0|1.00|Chat / Agents||10/10 facts, 4/4 reasoning, stable; q8_0 KV ~5.1GB; see docs/spark_matrix_benchmark.md"
    "Spark-X2.6-4B-64K-Q8|run_spark_x26_4b_64k_q8.sh|spark_x26_4b_64k_q8.log|2.5G|64k|q8_0|1.00|Chat / Agents / Low mem||10/10 facts, 4/4 reasoning, stable; lowest-memory GGUF ~3.9GB; see docs/spark_matrix_benchmark.md"
    "Spark-X2.6-4B-Abliterated-Uncensored-MLX-oQ4e-fp16-CTX-256K|run_spark_x26_4b_mlx_ctx256k.sh|spark_x26_4b_mlx_ctx256k.log|~2.5G shared|256k|n/a|0.00|Chat / Agents / MLX||10/10 facts, 4/4 reasoning w/ thinking, stable; ~2.8GB; THINKING=0 for speed; see docs/spark_matrix_benchmark.md"
    "Spark-X2.6-4B-Abliterated-Uncensored-MLX-oQ4e-fp16-CTX-128K|run_spark_x26_4b_mlx_ctx128k.sh|spark_x26_4b_mlx_ctx128k.log|~2.5G shared|128k|n/a|0.00|Chat / Agents / MLX||10/10 facts, 4/4 reasoning w/ thinking, stable; ~2.8GB; THINKING=0 for speed; see docs/spark_matrix_benchmark.md"
    "Spark-X2.6-4B-Abliterated-Uncensored-MLX-oQ4e-fp16-CTX-64K|run_spark_x26_4b_mlx_ctx64k.sh|spark_x26_4b_mlx_ctx64k.log|~2.5G shared|64k|n/a|0.00|Chat / Agents / MLX||10/10 facts, 4/4 reasoning w/ thinking, stable; ~2.8GB; THINKING=0 for speed; see docs/spark_matrix_benchmark.md"
)
MODEL_NAMES=(); MODEL_SCRIPTS=(); MODEL_LOGS=(); MODEL_SIZES=(); MODEL_CONTEXTS=()
MODEL_KV=(); MODEL_TEMPS=(); MODEL_ROLES=(); MODEL_ENV=(); MODEL_NOTES=()
for _entry in "${MODEL_ENTRIES[@]}"; do
    IFS='|' read -r _n _s _l _sz _c _k _t _r _e _note <<< "$_entry"
    MODEL_NAMES+=("$_n"); MODEL_SCRIPTS+=("$_s"); MODEL_LOGS+=("$_l")
    MODEL_SIZES+=("$_sz"); MODEL_CONTEXTS+=("$_c"); MODEL_KV+=("$_k")
    MODEL_TEMPS+=("$_t"); MODEL_ROLES+=("$_r"); MODEL_ENV+=("$_e")
    MODEL_NOTES+=("$_note")
done

# Match both absolute paths and relative launches (./llama.cpp/build/bin/...),
# otherwise a server started by hand with a relative path is never detected.
MODEL_PROC_PATTERN="llama.cpp/build/bin/llama-(cli|server)|llama.cpp-prism/build/bin/llama-(cli|server)|sdcpp/stable-diffusion.cpp/build/bin/sd-(cli|server)|spark-mlx-server"

# ═══════════════════════════════════════════════════════════════════════════════
#  UI COMPONENTS
# ═══════════════════════════════════════════════════════════════════════════════

print_header() {
    clear
    local mem_free
    mem_free=$(vm_stat 2>/dev/null | awk '/Pages free/ {gsub(/\./,"",$3); print int($3*4096/1024/1024)}' || echo "?")
    local mem_used
    mem_used=$(memory_pressure 2>/dev/null | awk '/percentage/ {print $NF; exit}' || echo "?")
    local running_model
    running_model=$(get_running_model_name)

    echo -e "${CYAN}╔══════════════════════════════════════════════════════════════════════════╗${NC}"
    echo -e "${CYAN}║${NC}  ${BOLD}${WHITE}🧠 LOCAL AI LAUNCHER${NC}${DIM} — Apple M4 · 16GB · Metal 4${NC}                       ${CYAN}║${NC}"
    echo -e "${CYAN}║${NC}  ${DIM}Quality-First · Hardware-Safe · Optimized${NC}                               ${CYAN}║${NC}"
    echo -e "${CYAN}╠══════════════════════════════════════════════════════════════════════════╣${NC}"
    if [[ -n "$running_model" ]]; then
        printf "${CYAN}║${NC}  ${GREEN}● Active:${NC} %-40s ${DIM}http://127.0.0.1:8080${NC}  ${CYAN}║${NC}\n" "$running_model"
    else
        echo -e "${CYAN}║${NC}  ${DIM}○ No model running${NC}                                                     ${CYAN}║${NC}"
    fi
    echo -e "${CYAN}╚══════════════════════════════════════════════════════════════════════════╝${NC}"
    echo
}

print_models() {
    echo -e "${GREEN}┌─ MODELS ──────────────────────────────────────────────────────────────┐${NC}"
    local active_id
    active_id=$(api_model_id 2>/dev/null || true)
    for i in "${!MODEL_NAMES[@]}"; do
        local idx=$((i + 1))
        local kv="${MODEL_KV[$i]}"
        local ctx="${MODEL_CONTEXTS[$i]}"
        local size="${MODEL_SIZES[$i]}"
        local role="${MODEL_ROLES[$i]}"
        local temp="${MODEL_TEMPS[$i]}"
        local badge="" base
        base="${MODEL_NAMES[$i]%% (*}"
        if [[ -n "$active_id" && "$active_id" == "$base" ]]; then
            badge=" ${BG_GREEN}${FG_BLACK}${BOLD} ACTIVE ${NC}"
        fi
        printf "${GREEN}│${NC} ${YELLOW}${BOLD}%d${NC}${DIM})${NC} %-34s ${DIM}%s │ %s │ KV:%s │ T:%-4s${NC} ${GREEN}│${NC}%b\n" \
            "$idx" "${MODEL_NAMES[$i]}" "$size" "$ctx" "$kv" "$temp" "$badge"
        printf "${GREEN}│${NC}    ${DIM}└─ %-62s${NC} ${GREEN}│${NC}\n" "$role"
        if [[ -n "${MODEL_NOTES[$i]}" ]]; then
            printf "${GREEN}│${NC}       ${DIM}%s${NC} ${GREEN}│${NC}\n" "${MODEL_NOTES[$i]}"
        fi
    done
    echo -e "${GREEN}└────────────────────────────────────────────────────────────────────────┘${NC}"
    echo
}

print_actions() {
    echo -e "${BLUE}┌─ BENCHMARKS ───────────────────────────────────────────────────────────┐${NC}"
    printf "${BLUE}│${NC} ${YELLOW}b${NC}) Full Quality Benchmark     ${YELLOW}t${NC}) Thermal / Sustained Load              ${BLUE}│${NC}\n"
    printf "${BLUE}│${NC} ${YELLOW}n${NC}) Needle-in-Haystack         ${YELLOW}r${NC}) View Reports                          ${BLUE}│${NC}\n"
    echo -e "${BLUE}└────────────────────────────────────────────────────────────────────────┘${NC}"
    echo -e "${CYAN}┌─ TOOLS ────────────────────────────────────────────────────────────────┐${NC}"
    printf "${CYAN}│${NC} ${YELLOW}s${NC}) System Info                ${YELLOW}l${NC}) List Models (details + GGUF metadata) ${CYAN}│${NC}\n"
    printf "${CYAN}│${NC} ${YELLOW}c${NC}) Custom Launch (advanced)   ${YELLOW}d${NC}) Open Docs Folder                      ${CYAN}│${NC}\n"
    printf "${CYAN}│${NC} ${YELLOW}m${NC}) Metrics Dashboard          ${YELLOW}p${NC}) Show Current Config                   ${CYAN}│${NC}\n"
    printf "${CYAN}│${NC} ${YELLOW}h${NC}) Health Check               ${YELLOW}k${NC}) Kill all / free memory                 ${CYAN}│${NC}\n"
    printf "${CYAN}│${NC} ${YELLOW}v${NC}) View server logs           ${YELLOW}x${NC}) Exit (Enter = refresh)                 ${CYAN}│${NC}\n"
    echo -e "${CYAN}└────────────────────────────────────────────────────────────────────────┘${NC}"
}

# ═══════════════════════════════════════════════════════════════════════════════
#  PROCESS MANAGEMENT
# ═══════════════════════════════════════════════════════════════════════════════

running_model_pids() {
    pgrep -f "$MODEL_PROC_PATTERN" 2>/dev/null || true
}

get_running_model_name() {
    # Prefer the model id reported by a genuinely READY server (server style).
    local id
    id=$(api_model_id 2>/dev/null || true)
    if [[ -n "$id" ]]; then
        echo "$(basename "$id")"
        return
    fi
    local pid
    pid=$(pgrep -f "$MODEL_PROC_PATTERN" 2>/dev/null | head -1 || true)
    if [[ -z "$pid" ]]; then
        echo ""
        return
    fi
    # Server may still be LOADING — show it from the command line.
    local cmd model_file model_arg
    cmd=$(ps -p "$pid" -o args= 2>/dev/null || echo "")
    model_arg=$(echo "$cmd" | sed -n 's/.*--model[= ]\([^ ]*\).*/\1/p' | head -1 || echo "")
    model_file=$(echo "$cmd" | grep -oE '/[^ ]*\.gguf' | head -1 || echo "")
    if [[ -n "$model_arg" ]]; then
        echo "$(basename "$model_arg") (loading)"
    elif [[ -n "$model_file" ]]; then
        echo "$(basename "$model_file" .gguf) (loading)"
    else
        echo "Unknown (PID: $pid)"
    fi
}

stop_running_model() {
    local pids
    pids=$(running_model_pids)
    if [[ -z "$pids" ]]; then
        return 0
    fi
    local name
    name=$(get_running_model_name)
    echo -e "${YELLOW}⏹  Stopping ${name:-model} (PID: $pids)...${NC}"
    kill $pids 2>/dev/null || true
    for _ in {1..30}; do
        pids=$(running_model_pids)
        [[ -z "$pids" ]] && break
        sleep 0.2
    done
    pids=$(running_model_pids)
    if [[ -n "$pids" ]]; then
        echo -e "${RED}⚠  Force-killing unresponsive process: $pids${NC}"
        kill -9 $pids 2>/dev/null || true
    fi
    # Wait for port to free
    for _ in {1..30}; do
        lsof -nP -iTCP:8080 -sTCP:LISTEN >/dev/null 2>&1 || break
        sleep 0.2
    done
    echo -e "${GREEN}✓  Stopped.${NC}"
}

# ═══════════════════════════════════════════════════════════════════════════════
#  MODEL LAUNCH — server-style cleanup, port guard and verified loading
# ═══════════════════════════════════════════════════════════════════════════════

# Free port 8080 / unified memory before launching anything new.
kill_conflicting_processes() {
    local pids
    pids=$(running_model_pids)
    if [[ -n "$pids" ]]; then
        echo -e "${YELLOW}⏹  Stopping $(get_running_model_name) (PID: $pids)...${NC}"
        kill $pids 2>/dev/null || true
        local i
        for i in {1..30}; do
            running_model_pids | grep -q . || break
            sleep 0.2
        done
        pids=$(running_model_pids)
        if [[ -n "$pids" ]]; then
            kill -9 $pids 2>/dev/null || true
            sleep 1
        fi
    fi
    # Never launch into an occupied port: the wrong model would answer.
    local frame=0
    for i in {1..20}; do
        lsof -nP -iTCP:8080 -sTCP:LISTEN >/dev/null 2>&1 || break
        spin_frame $frame "Waiting for port 8080 to be released..."
        ((frame++))
        sleep 1
    done
    echo -ne '\r\033[K'
    if lsof -nP -iTCP:8080 -sTCP:LISTEN >/dev/null 2>&1; then
        echo -e "${RED}✗  Port 8080 still occupied — aborting.${NC}"
        return 1
    fi
    return 0
}

# Wait until the server is TRULY ready: /health 200 AND /v1/models with an id,
# and the served model must match the script's alias.
wait_for_model_load() {
    local log_file="$1" expected="$2" launcher_pid="$3"
    local max_wait=240 start=$SECONDS last=0 frame=0 id
    tput civis 2>/dev/null || true

    while true; do
        local elapsed=$(( SECONDS - start ))

        if ! kill -0 "$launcher_pid" 2>/dev/null; then
            if ! pgrep -f "$MODEL_PROC_PATTERN" >/dev/null 2>&1; then
                tput cnorm 2>/dev/null || true
                echo -e "\r\033[K${BG_RED}${FG_BLACK}${BOLD} ✗ SERVER EXITED ${NC}"
                echo -e "${DIM}Last 15 lines of $log_file:${NC}"
                tail -n 15 "$log_file" 2>/dev/null | sed 's/^/    /'
                return 1
            fi
        fi

        id=$(api_model_id 2>/dev/null || true)
        if [[ -n "$id" ]]; then
            tput cnorm 2>/dev/null || true
            echo -ne '\r\033[K'
            if [[ -n "$expected" && "$(basename "$id")" != "$expected" ]]; then
                echo -e "${BG_RED}${FG_BLACK}${BOLD} ✗ MODEL MISMATCH ${NC}"
                echo -e "${RED}Port 8080 is serving:${NC} $id"
                echo -e "${RED}Expected:${NC} $expected — press ${BOLD}k${NC} and retry."
                return 1
            fi
            printf "  ${GREEN}✓${NC}  "
            progress_bar 100 34 "$GREEN"
            echo -e " ${GREEN}${BOLD}100%${NC}  ${BG_GREEN}${FG_BLACK}${BOLD} MODEL LOADED ${NC} ${DIM}($(fmt_duration "$elapsed"))${NC}"
            echo -e "  ${BOLD}Active model:${NC} ${CYAN}$id${NC}"
            curl -sf --max-time 2 http://127.0.0.1:8080/v1/models 2>/dev/null \
                | sed -n 's/.*"n_ctx"[[:space:]]*:[[:space:]]*\([0-9]*\).*/  Context: \1 tokens/p' | head -1
            return 0
        fi

        if [[ "$elapsed" -ge "$max_wait" ]]; then
            tput cnorm 2>/dev/null || true
            echo -e "\r\033[K${YELLOW}⚠  Timed out after $(fmt_duration "$max_wait") waiting for model load.${NC}"
            echo -e "   ${DIM}tail -f $log_file${NC}"
            return 1
        fi

        local pct=3 phase="Starting llama-server"
        if grep -q 'model loaded' "$log_file" 2>/dev/null; then
            pct=97; phase="Model loaded — verifying HTTP API"
        elif grep -q 'n_ctx_slot' "$log_file" 2>/dev/null; then
            pct=93; phase="Allocating KV cache and slots"
        elif grep -q 'llama threadpool init' "$log_file" 2>/dev/null; then
            pct=89; phase="Building compute graph"
        elif grep -q 'loading model' "$log_file" 2>/dev/null; then
            pct=45; phase="Loading tensors into RAM / Metal"
        elif grep -q 'llama_server: initializing' "$log_file" 2>/dev/null; then
            pct=8; phase="Initializing engine"
        fi
        [[ "$pct" -le "$last" ]] && pct=$last
        [[ "$pct" -gt 99 ]] && pct=99
        last=$pct

        local bar_color="$CYAN"
        [[ "$last" -ge 85 ]] && bar_color="$GREEN"
        local rss
        rss=$(ps -p "$launcher_pid" -o rss= 2>/dev/null | tr -d ' ')
        local stats=""
        [[ -n "$rss" ]] && stats="  ${DIM}│  RSS $(fmt_bytes $((rss * 1024)))${NC}"

        printf '\r\033[K  %s  ' "${SPINNER_FRAMES[$((frame % 10))]}"
        progress_bar "$last" 34 "$bar_color"
        printf ' %3d%% %s  %s%s' "$last" "$(fmt_duration "$elapsed")" "$phase" "$stats"
        ((frame++))
        sleep 0.5
    done
}

# Readiness for the image engine: sd-server has no /health or /v1/models;
# its own UI responds on 7860 once models are loaded. Loopback only, no OTP.
wait_for_image_server() {
    local log_file="$1" launcher_pid="$2"
    local max_wait=180 start=$SECONDS frame=0
    tput civis 2>/dev/null || true
    while true; do
        local elapsed=$(( SECONDS - start ))
        if curl -sf --max-time 2 http://127.0.0.1:7860/ >/dev/null 2>&1; then
            tput cnorm 2>/dev/null || true
            printf "  ${GREEN}✓${NC} "
            progress_bar 100 34 "$GREEN"
            echo -e " ${GREEN}${BOLD}100%${NC}  ${BG_GREEN}${FG_BLACK}${BOLD} IMAGE ENGINE READY ${NC} ${DIM}($(fmt_duration "$elapsed"))${NC}"
            echo -e "  ${BOLD}Web UI:${NC} ${CYAN}http://127.0.0.1:7860${NC} ${DIM}(loopback, no pairing/OTP)${NC}"
            return 0
        fi
        if ! kill -0 "$launcher_pid" 2>/dev/null; then
            tput cnorm 2>/dev/null || true
            echo -e "\r\033[K${BG_RED}${FG_BLACK}${BOLD} ✗ IMAGE ENGINE EXITED ${NC}"
            tail -n 15 "$log_file" 2>/dev/null | sed 's/^/    /'
            return 1
        fi
        if [[ "$elapsed" -ge "$max_wait" ]]; then
            tput cnorm 2>/dev/null || true
            echo -e "\r\033[K${YELLOW}⚠  Timed out after $(fmt_duration "$max_wait") waiting for sd-server.${NC}"
            echo -e "   ${DIM}tail -f $log_file${NC}"
            return 1
        fi
        spin_frame $frame "Loading FLUX.3 Klein diffusion + Qwen3-VL encoder (Metal)..."
        ((frame++))
        sleep 1
    done
}

start_model() {
    local script="$1" name="$2" idx="$3" env_extra="${4:-}"
    local log_file="$LOG_DIR/server_$(basename "$script" .sh)_$(date +%Y%m%d_%H%M%S).log"
    local is_image=0 port=8080
    echo "$script" | grep -qi 'flux' && { is_image=1; port=7860; }

    preflight_memory_check "$idx" || return 1
    kill_conflicting_processes || return 1
    if [[ "$is_image" == "1" ]] && lsof -nP -iTCP:7860 -sTCP:LISTEN >/dev/null 2>&1; then
        echo -e "${RED}✗  Port 7860 is occupied — stop the existing sd-server first.${NC}"
        return 1
    fi
    mkdir -p "$LOG_DIR"

    echo
    echo -e "${GREEN}╭──────────────────────────────────────────────────────────────╮${NC}"
    echo -e "${GREEN}│  🚀 Launching: ${WHITE}${BOLD}$name${NC}${GREEN}${NC}"
    [[ -n "$env_extra" ]] && echo -e "${GREEN}│  ${BLUE}Env:${NC}  ${DIM}$env_extra${NC}"
    echo -e "${GREEN}│  📡 Server:    ${WHITE}http://127.0.0.1:$port${NC}"
    echo -e "${GREEN}│  📄 Log:       ${DIM}$log_file${NC}"
    echo -e "${GREEN}╰──────────────────────────────────────────────────────────────╯${NC}"
    echo

    # Scope profile variables to THIS child only (server env_extra pattern).
    if [[ -n "$env_extra" ]]; then
        nohup env $env_extra bash "$script" > "$log_file" 2>&1 &
    else
        nohup bash "$script" > "$log_file" 2>&1 &
    fi
    RUNNING_PID=$!

    local expected="${name%% (*}"
    if [[ -n "$env_extra" ]] && echo "$env_extra" | grep -q 'MODEL_NAME=' 2>/dev/null; then
        expected=$(echo "$env_extra" | sed -n 's/.*MODEL_NAME=\([^ ]*\).*/\1/p')
    fi

    if [[ "$is_image" == "1" ]]; then
        if ! wait_for_image_server "$log_file" "$RUNNING_PID"; then
            read -p "Press Enter to return to menu..."
            return 1
        fi
    elif ! wait_for_model_load "$log_file" "$expected" "$RUNNING_PID"; then
        echo -e "${RED}✗  Model failed to load.${NC}"
        echo
        read -p "Press Enter to return to menu..."
        return 1
    fi
    if [[ "$is_image" == "0" ]]; then
        echo -e "  ${GREEN}✓${NC} PID ${RUNNING_PID} · ${DIM}Health ${WHITE}http://127.0.0.1:8080/health${NC}"
        echo -e "  ${DIM}Chat ${WHITE}http://127.0.0.1:8080${NC}${DIM} · API ${WHITE}http://127.0.0.1:8080/v1/chat/completions${NC}"
    fi
    echo
    read -p "Press Enter to return to menu..."
}

run_model() {
    local idx="$3"
    start_model "$1" "$2" "$idx" "${MODEL_ENV[$idx]:-}"
}

preflight_memory_check() {
    local idx="$1"
    # Rough memory estimates (model + KV cache at max context)
    local -a mem_estimates=(10 10 9 9 7 8 3 5 5 4 4 4)  # GiB/model
    local needed=${mem_estimates[$idx]}
    local available=16  # Total system RAM

    # memory_pressure reports *free* percentage ("System-wide memory free percentage").
    # Old code compared it as pressure and warned when memory was mostly FREE (>75%),
    # which blocked launches (including entry 9). Warn only when free memory is LOW.
    local free_pct
    free_pct=$(memory_pressure 2>/dev/null | awk '/free percentage/ {gsub(/%/,"",$NF); print $NF; exit}' || echo "100")

    if [[ "${free_pct:-100}" -lt 25 ]]; then
        echo -e "${RED}⚠  LOW FREE MEMORY (${free_pct}%)${NC}"
        echo -e "${YELLOW}   Model needs ~${needed} GiB. Close other apps first.${NC}"
        read -p "   Continue anyway? (y/N): " confirm
        if [[ "${confirm:-n}" != "y" && "${confirm:-n}" != "Y" ]]; then
            return 1
        fi
    fi
    return 0
}

# ── Recent server logs (server orchestrator show_logs, adapted) ──
show_logs() {
    echo
    echo -e "${CYAN}${BOLD}Recent server logs (top 20)${NC}"
    echo -e "${DIM}─────────────────────────────────────────────────────────────${NC}"
    local -a files=()
    local i=1 f
    while IFS= read -r f; do
        files[$i]="$f"
        local sz mt age color
        sz=$(stat -f '%z' "$f" 2>/dev/null || echo 0)
        mt=$(stat -f '%m' "$f" 2>/dev/null || echo 0)
        age=$(( $(date +%s) - mt ))
        color="$DIM"
        [[ "$age" -lt 300 ]] && color="$GREEN"
        printf "  ${YELLOW}%2d${NC}) %-52s ${color}%s${NC} ${DIM}%s${NC}\n" \
            "$i" "$(basename "$f")" "$(date -r "$mt" '+%b %d %H:%M' 2>/dev/null || echo '?')" "$(fmt_bytes "$sz")"
        ((i++))
        [[ "$i" -gt 20 ]] && break
    done < <(ls -t "$LOG_DIR"/*.log 2>/dev/null)

    [[ ${#files[@]} -eq 0 ]] && { echo -e "  ${DIM}No logs found in $LOG_DIR${NC}"; read -p "Press Enter..."; return; }

    echo
    read -p "  Number to view (or Enter to skip): " choice
    [[ -z "$choice" ]] && return
    local chosen=""
    if [[ "$choice" =~ ^[0-9]+$ ]] && [[ -n "${files[$choice]:-}" ]]; then
        chosen="${files[$choice]}"
    fi
    if [[ -n "$chosen" ]]; then
        echo
        echo -e "${CYAN}${BOLD}$(basename "$chosen") — last 50 lines${NC}"
        tail -n 50 "$chosen"
        echo -e "${DIM}Live: tail -f $chosen${NC}"
    else
        echo -e "${RED}✗ Log not found${NC}"
    fi
    read -p "Press Enter to continue..."
}

# ═══════════════════════════════════════════════════════════════════════════════
#  BENCHMARKS
# ═══════════════════════════════════════════════════════════════════════════════

run_benchmark() {
    local script="$1"
    local name="$2"
    stop_running_model
    echo
    echo -e "${BLUE}╭──────────────────────────────────────────────────────────────╮${NC}"
    echo -e "${BLUE}│  📊 Benchmark: ${WHITE}${BOLD}$name${NC}"
    echo -e "${BLUE}│  ${DIM}This may take a while. Results → $BENCH_DIR/results/${NC}"
    echo -e "${BLUE}╰──────────────────────────────────────────────────────────────╯${NC}"
    echo
    sleep 1
    bash "$script"
    echo
    read -p "Press Enter to continue..."
}

# ═══════════════════════════════════════════════════════════════════════════════
#  UTILITY FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

list_models() {
    echo
    echo -e "${CYAN}${BOLD}Model Details:${NC}"
    echo -e "${DIM}─────────────────────────────────────────────────────${NC}"
    for f in "$MODELS_DIR"/*.gguf; do
        [[ -f "$f" ]] || continue
        local name
        name=$(basename "$f")
        local size
        size=$(ls -lh "$f" | awk '{print $5}')
        local modified
        modified=$(stat -f "%Sm" -t "%Y-%m-%d" "$f" 2>/dev/null || echo "unknown")
        echo -e "  ${WHITE}${BOLD}$name${NC}"
        echo -e "  ${DIM}Size: $size | Modified: $modified${NC}"
        # Quick GGUF metadata peek
        "$LLAMA_DIR/build/bin/llama-cli" -m "$f" --dump-gguf 2>/dev/null | head -15 || true
        echo
    done
    # MLX models are directories (config.json + model.safetensors), not *.gguf files.
    for f in "$MODELS_DIR"/*; do
        [[ -d "$f" ]] || continue
        [[ -f "$f/config.json" && -f "$f/model.safetensors" ]] || continue
        local name
        name=$(basename "$f")
        local size
        size=$(du -shL "$f" 2>/dev/null | awk '{print $1}')
        echo -e "  ${WHITE}${BOLD}$name${NC} ${DIM}(MLX)${NC}"
        echo -e "  ${DIM}Size: $size | Format: mlx | Weights: $(basename "$(readlink "$f/model.safetensors" 2>/dev/null || echo "$f/model.safetensors")")${NC}"
        echo
    done
    read -p "Press Enter to continue..."
}

system_info() {
    echo
    echo -e "${CYAN}${BOLD}╭── System Information ────────────────────────────────────────╮${NC}"
    echo -e "${CYAN}│${NC}  ${WHITE}CPU:${NC}      $(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo 'Apple M4')"
    echo -e "${CYAN}│${NC}  ${WHITE}Cores:${NC}    $(sysctl -n hw.ncpu) total ($(sysctl -n hw.perflevel0.physicalcpu) P + $(sysctl -n hw.perflevel1.physicalcpu) E)"
    echo -e "${CYAN}│${NC}  ${WHITE}RAM:${NC}      $(sysctl -n hw.memsize | awk '{printf "%.0f GB", $1/1024/1024/1024}')"
    echo -e "${CYAN}│${NC}  ${WHITE}GPU:${NC}      Apple M4 (Metal 4, Apple Family 9)"
    echo -e "${CYAN}│${NC}  ${WHITE}GPU WS:${NC}   ~12.7 GB recommended working set"

    # Memory pressure
    local pressure
    pressure=$(memory_pressure 2>/dev/null | awk '/percentage/ {print $NF; exit}' || echo "unknown")
    local pressure_color="$GREEN"
    if [[ "$pressure" =~ ^[0-9]+% ]]; then
        local pct=${pressure%\%}
        [[ "$pct" -gt 50 ]] && pressure_color="$YELLOW"
        [[ "$pct" -gt 75 ]] && pressure_color="$RED"
    fi
    echo -e "${CYAN}│${NC}  ${WHITE}Mem Prs:${NC}  ${pressure_color}${pressure}${NC}"

    # Swap
    local swap
    swap=$(sysctl -n vm.swapusage 2>/dev/null | awk '{print $6}' || echo "unknown")
    echo -e "${CYAN}│${NC}  ${WHITE}Swap:${NC}     $swap used"

    echo -e "${CYAN}│${NC}"

    # llama.cpp versions
    local llama_ver
    llama_ver=$("$LLAMA_DIR/build/bin/llama-cli" --version 2>/dev/null | head -1 || echo "unknown")
    echo -e "${CYAN}│${NC}  ${WHITE}llama:${NC}    $llama_ver"
    local llama_git
    llama_git=$(cd "$LLAMA_DIR" && git log -1 --oneline 2>/dev/null || echo "unknown")
    echo -e "${CYAN}│${NC}  ${WHITE}Git:${NC}      $llama_git"

    if [[ -d "$PRISM_DIR" ]]; then
        local prism_ver
        prism_ver=$("$PRISM_DIR/build/bin/llama-cli" --version 2>/dev/null | head -1 || echo "unknown")
        echo -e "${CYAN}│${NC}  ${WHITE}Prism:${NC}    $prism_ver"
        local prism_git
        prism_git=$(cd "$PRISM_DIR" && git log -1 --oneline 2>/dev/null || echo "unknown")
        echo -e "${CYAN}│${NC}  ${WHITE}P.Git:${NC}    $prism_git"
    fi

    # Running model
    local running
    running=$(get_running_model_name)
    if [[ -n "$running" ]]; then
        echo -e "${CYAN}│${NC}"
        echo -e "${CYAN}│${NC}  ${GREEN}● Running:${NC} $running"
        local pids
        pids=$(running_model_pids)
        echo -e "${CYAN}│${NC}  ${DIM}  PID: $pids${NC}"
    fi

    echo -e "${CYAN}╰──────────────────────────────────────────────────────────────╯${NC}"
    echo
    read -p "Press Enter to continue..."
}

show_config() {
    echo
    echo -e "${CYAN}${BOLD}Current Model Configurations:${NC}"
    echo -e "${DIM}═══════════════════════════════════════════════════════════════${NC}"
    echo
    printf "${BOLD}%-32s %6s %6s %6s %5s %5s %5s %5s %5s${NC}\n" \
        "Model" "Ctx" "Batch" "UBatch" "Thrd" "Temp" "TopP" "TopK" "KV"
    echo -e "${DIM}$(printf '─%.0s' {1..90})${NC}"
    printf "%-32s %6s %6s %6s %5s %5s %5s %5s %5s\n" \
        "Gemma-4-E4B-Q6_K"     "128k" "2048" "512" "6" "0.15" "0.90" "40" "q8_0"
    printf "%-32s %6s %6s %6s %5s %5s %5s %5s %5s\n" \
        "Nemotron-3.5-Bolt-Q4_K_M"  " 64k" "2048" "512" "6" "0.10" "0.90" "40" "q8_0"
    printf "%-32s %6s %6s %6s %5s %5s %5s %5s %5s\n" \
        "FLUX.3-Image-Klein"   "image"   "-"   "-" "-"    "-"    "-"   "-"    "-"
    printf "%-32s %6s %6s %6s %5s %5s %5s %5s %5s\n" \
        "LFM2.5-8B-A1B-GTAPv3" "128k" "2048" "512" "6" "0.60" "0.95" "20" "q8_0"
    printf "%-32s %6s %6s %6s %5s %5s %5s %5s %5s\n" \
        "Holo-3.1-4B-Q6_K"     "256k" "2048" "512" "6" "1.00" "0.95" "20" "q8_0"
    printf "%-32s %6s %6s %6s %5s %5s %5s %5s %5s\n" \
        "Granite-4.0-H-350M"    "  1M" "2048" "512" "6" "0.60" "0.90" "40" "q8_0"
    printf "%-32s %6s %6s %6s %5s %5s %5s %5s %5s\n" \
        "Granite-4.0-H-Micro"   "256k" "2048" "512" "6" "0.60" "0.90" "40" "q8_0"
    printf "%-32s %6s %6s %6s %5s %5s %5s %5s %5s\n" \
        "Spark-X2.6-4B-128K-Q8" "128k" "2048" "512" "4" "1.00" "0.95" "20" "q8_0"
    printf "%-32s %6s %6s %6s %5s %5s %5s %5s %5s\n" \
        "Spark-X2.6-4B-64K-Q8"  " 64k" "2048" "512" "4" "1.00" "0.95" "20" "q8_0"
    printf "%-32s %6s %6s %6s %5s %5s %5s %5s %5s\n" \
        "Spark-MLX-CTX-256K" "256k" "512" "-" "-" "0.00" "1.00" "0" "n/a"
    printf "%-32s %6s %6s %6s %5s %5s %5s %5s %5s\n" \
        "Spark-MLX-CTX-128K" "128k" "512" "-" "-" "0.00" "1.00" "0" "n/a"
    printf "%-32s %6s %6s %6s %5s %5s %5s %5s %5s\n" \
        "Spark-MLX-CTX-64K"  " 64k" "512" "-" "-" "0.00" "1.00" "0" "n/a"
    echo
    echo -e "${DIM}FLUX.3 image: sd.cpp Metal, UI http://127.0.0.1:7860, no pairing/OTP${NC}"
    echo -e "${DIM}LFM8B: full Metal, ~80 tok/s, 128K native (262144 extrapolated)${NC}"
    echo -e "${DIM}All models: GPU=full (ngl 99) | FlashAttn=on | mmap+mlock | Parallel=1${NC}"
    echo -e "${DIM}Changes from previous: batch 8→2048 (7x faster PP), threads 10→6 (P-cores), KV f16→q8_0${NC}"
    echo
    read -p "Press Enter to continue..."
}

metrics_dashboard() {
    local running
    running=$(get_running_model_name)
    if [[ -z "$running" ]]; then
        echo -e "${RED}No model running. Start a model first.${NC}"
        sleep 2
        return
    fi

    echo
    echo -e "${CYAN}${BOLD}📊 Metrics Dashboard — $running${NC}"
    echo -e "${DIM}─────────────────────────────────────────────────────${NC}"

    # Try /metrics endpoint
    local metrics
    metrics=$(curl -sf http://127.0.0.1:8080/metrics 2>/dev/null || echo "")
    if [[ -n "$metrics" ]]; then
        echo "$metrics" | grep -E "^(llama_|llamacpp_)" | while IFS= read -r line; do
            echo -e "  ${DIM}$line${NC}"
        done
    else
        echo -e "  ${YELLOW}Metrics endpoint not responding. Try /health instead:${NC}"
    fi

    # Always show /health
    echo
    local health
    health=$(curl -sf http://127.0.0.1:8080/health 2>/dev/null || echo "unavailable")
    echo -e "  ${WHITE}Health:${NC} $health"

    # /slots info
    local slots
    slots=$(curl -sf http://127.0.0.1:8080/slots 2>/dev/null || echo "")
    if [[ -n "$slots" ]] && command -v python3 >/dev/null 2>&1; then
        echo
        echo -e "  ${WHITE}Slots:${NC}"
        echo "$slots" | python3 -c '
import sys, json
try:
    data = json.load(sys.stdin)
    for s in data:
        state = s.get("state", "?")
        n_ctx = s.get("n_ctx", "?")
        n_predict = s.get("n_predict", "?")
        prompt_n = s.get("prompt_n", 0)
        predicted_n = s.get("predicted_n", 0)
        print(f"    Slot {s.get(\"id\",\"?\")}: state={state} ctx={n_ctx} prompt_tokens={prompt_n} generated={predicted_n}")
except: pass
' 2>/dev/null || true
    fi

    echo
    read -p "Press Enter to continue..."
}

health_check() {
    echo
    echo -e "${CYAN}${BOLD}🏥 Health Check${NC}"
    echo -e "${DIM}─────────────────────────────────────────────────────${NC}"

    # 1. Memory pressure
    local pressure
    pressure=$(memory_pressure 2>/dev/null | awk '/percentage/ {gsub(/%/,"",$NF); print $NF; exit}' || echo "0")
    if [[ "${pressure:-0}" -lt 50 ]]; then
        echo -e "  ${GREEN}✓${NC} Memory pressure: ${pressure}% (normal)"
    elif [[ "${pressure:-0}" -lt 75 ]]; then
        echo -e "  ${YELLOW}⚠${NC} Memory pressure: ${pressure}% (elevated)"
    else
        echo -e "  ${RED}✗${NC} Memory pressure: ${pressure}% (HIGH — close apps!)"
    fi

    # 2. Swap
    local swap_used
    swap_used=$(sysctl -n vm.swapusage 2>/dev/null | awk '{gsub(/M/,"",$6); print $6}' || echo "0")
    if [[ "${swap_used:-0}" == "0.00" || "${swap_used:-0}" == "0" ]]; then
        echo -e "  ${GREEN}✓${NC} Swap: none used"
    else
        echo -e "  ${YELLOW}⚠${NC} Swap: ${swap_used}M used (should be 0 for best perf)"
    fi

    # 3. Thermal
    local thermal
    thermal=$(pmset -g therm 2>/dev/null | tail -1 || echo "unknown")
    if echo "$thermal" | grep -qi "normal\|no thermal" 2>/dev/null; then
        echo -e "  ${GREEN}✓${NC} Thermal: normal"
    else
        echo -e "  ${YELLOW}⚠${NC} Thermal: $thermal"
    fi

    # 4. llama.cpp binaries
    if [[ -x "$LLAMA_DIR/build/bin/llama-server" ]]; then
        echo -e "  ${GREEN}✓${NC} llama-server: present"
    else
        echo -e "  ${RED}✗${NC} llama-server: missing!"
    fi
    if [[ -x "$PRISM_DIR/build/bin/llama-server" ]]; then
        echo -e "  ${GREEN}✓${NC} llama-server (Prism): present"
    else
        echo -e "  ${RED}✗${NC} llama-server (Prism): missing!"
    fi

    # 5. Models
    local model_count mlx_count
    model_count=$(find "$MODELS_DIR" -name "*.gguf" -type f 2>/dev/null | wc -l | tr -d ' ')
    mlx_count=$(find "$MODELS_DIR" -mindepth 2 -maxdepth 2 -name "model.safetensors" 2>/dev/null | wc -l | tr -d ' ')
    echo -e "  ${GREEN}✓${NC} Models found: $((model_count + mlx_count)) (GGUF: $model_count, MLX: $mlx_count)"

    # 6. Port 8080
    if lsof -nP -iTCP:8080 -sTCP:LISTEN >/dev/null 2>&1; then
        local running
        running=$(get_running_model_name)
        echo -e "  ${GREEN}●${NC} Port 8080: in use (${running:-unknown model})"
    else
        echo -e "  ${DIM}○${NC} Port 8080: free"
    fi

    # 7. Disk space
    local disk_avail
    disk_avail=$(df -h ${HOME} 2>/dev/null | awk 'NR==2 {print $4}')
    echo -e "  ${GREEN}✓${NC} Disk available: $disk_avail"

    echo
    read -p "Press Enter to continue..."
}

custom_launch() {
    echo
    echo -e "${CYAN}${BOLD}Custom llama-server Launch${NC}"
    echo -e "${DIM}─────────────────────────────────────────────────────${NC}"
    echo -e "${DIM}Defaults are optimized for M4/16GB. Press Enter to accept.${NC}"
    echo

    echo "Available models:"
    local -a model_files=()
    local i=1
    for f in "$MODELS_DIR"/*.gguf; do
        [[ -f "$f" ]] || continue
        model_files+=("$f")
        local size
        size=$(ls -lh "$f" | awk '{print $5}')
        echo "  $i) $(basename "$f") ($size)"
        ((i++))
    done
    echo
    read -p "Select model number: " model_num
    if [[ -z "$model_num" || "$model_num" -lt 1 || "$model_num" -gt ${#model_files[@]} ]]; then
        echo -e "${RED}Invalid selection.${NC}"
        sleep 1
        return
    fi
    local model="${model_files[$((model_num-1))]}"

    echo
    echo -e "${DIM}Optimized defaults shown in brackets:${NC}"
    read -p "  Context       [131072]: " ctx;    ctx=${ctx:-131072}
    read -p "  Threads       [6]:      " th;     th=${th:-6}
    read -p "  Batch         [2048]:   " bt;     bt=${bt:-2048}
    read -p "  UBatch        [512]:    " ubt;    ubt=${ubt:-512}
    read -p "  Temp          [0.15]:   " tmp;    tmp=${tmp:-0.15}
    read -p "  Top-P         [0.90]:   " tp;     tp=${tp:-0.90}
    read -p "  Top-K         [40]:     " tk;     tk=${tk:-40}
    read -p "  Min-P         [0.05]:   " mp;     mp=${mp:-0.05}
    read -p "  GPU Layers    [99]:     " gl;     gl=${gl:-99}
    read -p "  Flash Attn    [on]:     " fa;     fa=${fa:-on}
    read -p "  KV type K     [q8_0]:   " ctk;    ctk=${ctk:-q8_0}
    read -p "  KV type V     [q8_0]:   " ctv;    ctv=${ctv:-q8_0}
    read -p "  Mode (server/cli) [server]: " mode; mode=${mode:-server}

    echo
    echo -e "${GREEN}Launching...${NC}"

    local binary
    if [[ "$mode" == "cli" ]]; then
        binary="$LLAMA_DIR/build/bin/llama-cli"
        "$binary" \
            -m "$model" \
            -c "$ctx" \
            -t "$th" \
            -b "$bt" \
            -ub "$ubt" \
            -ngl "$gl" \
            -fa "$fa" \
            -ctk "$ctk" \
            -ctv "$ctv" \
            -lm mmap+mlock \
            --temp "$tmp" \
            --top-p "$tp" \
            --top-k "$tk" \
            --min-p "$mp" \
            --color \
            -cnv
    else
        stop_running_model
        local log_file="$LOG_DIR/server_custom_$(date +%Y%m%d_%H%M%S).log"
        "$LLAMA_DIR/build/bin/llama-server" \
            -m "$model" \
            --host 127.0.0.1 \
            --port 8080 \
            -c "$ctx" \
            -t "$th" \
            -b "$bt" \
            -ub "$ubt" \
            -np 1 \
            -ngl "$gl" \
            -fa "$fa" \
            -ctk "$ctk" \
            -ctv "$ctv" \
            -lm mmap+mlock \
            --temp "$tmp" \
            --top-p "$tp" \
            --top-k "$tk" \
            --min-p "$mp" \
            --metrics \
            --jinja \
            > "$log_file" 2>&1 &
        echo -e "${GREEN}Server started (PID: $!). Log: $log_file${NC}"
        sleep 3
        if curl -sf http://127.0.0.1:8080/health >/dev/null 2>&1; then
            echo -e "${GREEN}✓  Ready at http://127.0.0.1:8080${NC}"
        else
            echo -e "${YELLOW}⏳ Still loading...${NC}"
        fi
    fi
    echo
    read -p "Press Enter to continue..."
}

view_reports() {
    echo
    echo -e "${CYAN}${BOLD}📋 Benchmark Reports${NC}"
    echo -e "${DIM}─────────────────────────────────────────────────────${NC}"

    local -a files=()
    local i=1
    if [[ -d "$BENCH_DIR/results" ]]; then
        while IFS= read -r f; do
            files+=("$f")
            local size
            size=$(ls -lh "$BENCH_DIR/results/$f" | awk '{print $5}')
            local date_str
            date_str=$(echo "$f" | grep -oE '[0-9]{8}_[0-9]{6}' | head -1 || echo "")
            printf "  ${YELLOW}%2d${NC}) %-55s ${DIM}%s${NC}\n" "$i" "$f" "$size"
            ((i++))
        done < <(ls -t "$BENCH_DIR/results/" 2>/dev/null | head -20)
    fi

    if [[ ${#files[@]} -eq 0 ]]; then
        echo -e "  ${DIM}No reports found.${NC}"
        read -p "Press Enter to continue..."
        return
    fi

    echo
    read -p "Enter number to view (or Enter to skip): " num
    if [[ -n "$num" && "$num" -ge 1 && "$num" -le ${#files[@]} ]]; then
        less "$BENCH_DIR/results/${files[$((num-1))]}"
    fi
}

open_docs() {
    open "$DOCS_DIR" 2>/dev/null || xdg-open "$DOCS_DIR" 2>/dev/null || echo "Open $DOCS_DIR manually"
}

# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN LOOP
# ═══════════════════════════════════════════════════════════════════════════════

main() {
    # Create log dir if needed
    mkdir -p "$LOG_DIR"

    while true; do
        print_header
        print_models
        print_actions
        echo
        echo -ne "${YELLOW}${BOLD}❯ ${NC}${DIM}(Enter = refresh)${NC} "
        read -r choice

        # Empty input = quick status refresh (server behaviour).
        [[ -z "$choice" ]] && continue

        # Any numeric choice within the registry is a model launch (was hardcoded 1-8).
        # Keep this generic so adding MODEL_ENTRIES lines cannot break the menu.
        if [[ "$choice" =~ ^[0-9]+$ ]] && (( choice >= 1 && choice <= ${#MODEL_NAMES[@]} )); then
            local idx=$((choice - 1))
            run_model "$SCRIPTS_DIR/${MODEL_SCRIPTS[$idx]}" "${MODEL_NAMES[$idx]}" "$idx"
            continue
        fi

        case "$choice" in
            b) run_benchmark "$BENCH_DIR/run_quality_benchmarks.sh" "Full Quality Benchmark" ;;
            t) run_benchmark "$BENCH_DIR/thermal_sustained.sh" "Thermal / Sustained Load" ;;
            n) run_benchmark "$BENCH_DIR/needle_haystack.sh" "Needle-in-Haystack" ;;
            r) view_reports ;;
            k) kill_conflicting_processes; echo -e "${GREEN}✓ All model processes stopped.${NC}"; sleep 1 ;;
            v) show_logs ;;
            d) open_docs ;;
            l) list_models ;;
            s) system_info ;;
            c) custom_launch ;;
            m) metrics_dashboard ;;
            p) show_config ;;
            h) health_check ;;
            x) echo -e "${GREEN}👋 Goodbye!${NC}"; exit 0 ;;
            q) echo -e "${GREEN}👋 Goodbye!${NC}"; exit 0 ;;
            *)
                echo -e "${RED}Invalid option '$choice'. Try again.${NC}"
                sleep 1
                ;;
        esac
    done
}

main "$@"
