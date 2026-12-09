#!/bin/sh
# Best-effort live model/context sync, then launch hermes.
# Supports llama.cpp GGUF (remote and local) AND spark-mlx-server / MLX spark2_5 on localhost.
# Never blocks hermes; unreachable local/remote servers are no-ops.
set -eu

HERMES_HOME="${HERMES_HOME:-$HOME/.hermes}"
HERMES_AGENT_BIN="${HERMES_AGENT_BIN:-$HERMES_HOME/hermes-agent/.hermes/bin/hermes}"
HERMES_BIN="${HERMES_BIN:-$HOME/.local/bin/hermes}"

# Local model server. For spark-mlx-server on another port, set:
# LOCAL_BASE_URL=http://127.0.0.1:18080/v1
LOCAL_BASE_URL="${LOCAL_BASE_URL:-http://127.0.0.1:8080/v1}"
REMOTE_BASE_URL="${REMOTE_BASE_URL:-http://<REMOTE_HOST>:8080/v1}"
export LOCAL_BASE_URL REMOTE_BASE_URL

# `hermes --run-module` uses the Hermes runtime and preserves config/YAML dependencies.
"$HERMES_AGENT_BIN" --run-module sync_hermes_models >/dev/null 2>&1 || true

# Existing ~/.local/bin/hermes shim also runs sync_local_alias.py; harmless and idempotent.
# sync_local_alias.py only touches model.aliases.local, never model.default/server.
exec "$HERMES_BIN" "$@"
