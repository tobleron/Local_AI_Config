#!/bin/sh
# Install hermes_auto.sh + sync scripts. Does not install Hermes, llama.cpp, or config.yaml.
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
HERMES_HOME=${1:-${HERMES_HOME:-$HOME/.hermes}}
BIN_DIR=${2:-$HOME/.local/bin}
HERMES_AGENT_ROOT="$HERMES_HOME/hermes-agent"

mkdir -p "$HERMES_HOME" "$BIN_DIR" "$HERMES_AGENT_ROOT"

cp "$SCRIPT_DIR/hermes_auto.sh" "$BIN_DIR/hermes_auto.sh"
cp "$SCRIPT_DIR/sync_local_alias.py" "$HERMES_HOME/sync_local_alias.py"
cp "$SCRIPT_DIR/sync_hermes_models.py" "$HERMES_AGENT_ROOT/sync_hermes_models.py"

chmod +x "$BIN_DIR/hermes_auto.sh"

# sync_local_alias.py in backup may contain ${HOME}/.hermes/config.yaml. Patch for this Mac.
CONFIG_PATH="$HERMES_HOME/config.yaml"
SYNC_LOCAL="$HERMES_HOME/sync_local_alias.py"
python3 - "$SYNC_LOCAL" "$CONFIG_PATH" <<'PY'
import pathlib
import sys
p = pathlib.Path(sys.argv[1])
target = sys.argv[2]
s = p.read_text(encoding="utf-8")
s = s.replace('CONFIG = "${HOME}/.hermes/config.yaml"', 'CONFIG = ' + repr(target))
# tolerate single quotes if a copy was made differently
s = s.replace("CONFIG = '${HOME}/.hermes/config.yaml'", 'CONFIG = ' + repr(target))
p.write_text(s, encoding="utf-8")
PY

echo "Installed hermes_auto.sh -> $BIN_DIR/hermes_auto.sh"
echo "Installed sync_local_alias.py -> $SYNC_LOCAL"
echo "Installed sync_hermes_models.py -> $HERMES_AGENT_ROOT/sync_hermes_models.py"
echo "Patched sync_local_alias.py CONFIG -> $CONFIG_PATH"
echo "Hermes itself must already be installed; HERMES_BIN defaults to $HOME/.local/bin/hermes"
echo "PATH example: export PATH=\"$BIN_DIR:\$PATH\""
