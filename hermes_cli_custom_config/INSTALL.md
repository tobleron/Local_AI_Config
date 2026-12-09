# Fresh macOS install checklist

1. Install macOS command line tools, `python3`, `curl`, `bash`.
2. Install Hermes CLI agent first. Verify `hermes --version`.
3. Find `HERMES_HOME` (default `$HOME/.hermes`) and `HERMES_AGENT_BIN`. Verify `$HERMES_HOME/hermes-agent/.hermes/bin/hermes --version`.
4. Verify `~/.local/bin/hermes`. Add `~/.local/bin` to `PATH`.
5. Unpack `hermes_auto_backup`.
6. Run `sh restore.sh "$HERMES_HOME" "$HOME/.local/bin"`.
7. Patch `sync_local_alias.py` `CONFIG` to `$HERMES_HOME/config.yaml`. `restore.sh` attempts this.
8. Install `sync_hermes_models.py` at `$HERMES_HOME/hermes-agent/sync_hermes_models.py`. `restore.sh` copies it.
9. Ensure `config.yaml` exists. Do not replace whole `config.yaml`; merge `config.example.yaml`.
10. Set `REMOTE_BASE_URL`, `LOCAL_BASE_URL`, `HERMES_BIN`, `HERMES_AGENT_BIN`, `HERMES_HOME` as needed.
11. Start llama.cpp local on `http://localhost:8080/v1` or set `LOCAL_BASE_URL`.
12. Verify server `http://<REMOTE_HOST>:8080/v1` or set `REMOTE_BASE_URL`.
13. `chmod +x hermes_auto.sh restore.sh`.
14. `PATH="$HOME/.local/bin:$PATH"`.
15. `hermes_auto.sh`.
16. Inspect `model.default`, `model.context_length`, `model.aliases.local`, `model.aliases.remote`, `custom_providers.llama.cpp`, `custom_providers.llama.cpp-local`.
17. Verify `n_ctx`, not `n_ctx_train`, matches `context_length`.
18. Keep `agent.reasoning_effort` separate. Do not set global `xhigh` blindly.
19. `master.sh` itself is not included; restore your local `master.sh` + llama.cpp builds + models separately.
