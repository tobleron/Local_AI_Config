# Redo everything later on fresh macOS — prompt

Paste this back to the AI assistant. Adjust `BACKUP_ARCHIVE`, `HOME`, `LOCAL_BASE_URL`, `REMOTE_BASE_URL`, `HERMES_HOME`, `HERMES_BIN`, `HERMES_AGENT_BIN` as needed. The user says it works; keep behavior faithful.

```text
I am on a fresh macOS install. Redo everything from scratch.

Goal:
Create `hermes_auto.sh`, install it on PATH, run it to sync Hermes CLI agent config with ONLY truly running models locally and remotely on the server, including actual llama.cpp context window.

Backup reference:
Use the attached backup folder/archive `hermes_auto_backup.tar.gz`. It contains:
- hermes_auto.sh
- sync_hermes_models.py
- sync_local_alias.py
- restore.sh
- README.md
- INSTALL.md
- config.example.yaml
- PROMPT.md
- manifest.txt

Do not test it though unless I explicitly allow testing. Only make sure code is correct and valid. Restore faithfully.

Prerequisites on fresh macOS:
- install macOS command line tools, python3, curl, bash
- install Hermes CLI agent first; verify `hermes --version`
- HERMES_HOME defaults to `$HOME/.hermes`
- HERMES_BIN defaults to `$HOME/.local/bin/hermes`
- HERMES_AGENT_BIN defaults to `$HOME/.hermes/hermes-agent/.hermes/bin/hermes`
- hermes-agent launcher is `$HERMES_HOME/hermes-agent/.hermes/bin/hermes`
- `~/.local/bin` on PATH
- local llama.cpp server `http://localhost:8080/v1` or LOCAL_BASE_URL
- server `http://<REMOTE_HOST>:8080/v1` or REMOTE_BASE_URL
- local master.sh + llama.cpp + models are separate and not in this backup

Tasks:
1. Unpack `hermes_auto_backup.tar.gz`.
2. `sh restore.sh "$HERMES_HOME" "$HOME/.local/bin"` (or `HERMES_HOME=... sh restore.sh ...`).
3. Install `hermes_auto.sh` at `~/.local/bin/hermes_auto.sh`, chmod +x, PATH `$HOME/.local/bin`.
4. Install `sync_local_alias.py` at `$HERMES_HOME/sync_local_alias.py`.
5. Patch `sync_local_alias.py` `CONFIG` from `${HOME}/.hermes/config.yaml` to `$HERMES_HOME/config.yaml`.
6. Install `sync_hermes_models.py` at `$HERMES_HOME/hermes-agent/sync_hermes_models.py`.
7. Ensure `hermes --run-module sync_hermes_models` can import `hermes_cli.config` + `hermes_constants`.
8. Keep `~/.local/bin/hermes` working. `hermes_auto.sh` `exec "$HERMES_BIN" "$@"` after `$HERMES_AGENT_BIN --run-module sync_hermes_models || true`.
9. Create/merge `$HERMES_HOME/config.yaml`; do not replace whole file; do not include secrets. Use `config.example.yaml` as a merge reference only.
10. `hermes_auto.sh` must NOT overwrite `config.yaml`. It must only surgically update:
   - model.default
   - model.context_length
   - model.aliases.remote
   - model.aliases.local
   - custom_providers.llama.cpp
   - custom_providers.llama.cpp-local
   - models.<id>.context_length
   - context_length
   - models_discovered
   Backup `config.yaml.bak-hermes-auto`. Preserve unrelated settings.
11. Model sync semantics:
   - best-effort; unreachable local/remote no-op
   - `_sync_endpoint` probes local `LOCAL_BASE_URL` default `http://localhost:8080/v1`
   - server `REMOTE_BASE_URL`, `model.aliases.remote.base_url`, `model.base_url`, default `http://<REMOTE_HOST>:8080/v1`
   - `/v1/models`, fallback `/models`
   - ONLY truly running/loaded models when `status` exists (`status.value`/`status.state` in `loaded`/`ready`); no `autoload`
   - `_props` uses `autoload=false`
   - `/props?model=...&autoload=false`, `/v1/props?model=...&autoload=false`
   - llama.cpp `n_ctx`, NOT `n_ctx_train`; `n_ctx_train` last resort
   - `/props`, then `/v1/models meta.n_ctx`, then `n_ctx_train`
   - sorted; first currently served model active
   - local `model.aliases.local`, `custom_providers.llama.cpp-local`
   - server `model.aliases.remote`, `custom_providers.llama.cpp`
   - `model.default` + `model.context_length` on matching server route only
   - no local `model.default`
   - `_save_discovered_models_to_config` inside Hermes also persists discovered `custom_providers.*.models` + `context_length`
12. `sync_local_alias.py` `_load_direct_aliases` compatibility: `DirectAlias.context_length`, `model.aliases.*.context_length`, `model_aliases.*.context_length`, `_resolve_context_length` before custom_providers.
13. No-local-server stale `model.aliases.local` caveat: `_sync_alias` not called; existing local fields can remain stale.
14. Separate `agent.reasoning_effort` issue NOT part of model/context sync:
   - `agent.reasoning_effort: high` sends high
   - Bonsai `Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0` accepts `xhigh`,`medium`,`low`, rejects `high`
   - `CustomProfile.supported_reasoning_efforts` hardcoded `OPENAI_COMPAT_WIRE_EFFORTS`
   - `clamp_effort('high',('xhigh','medium','low'))` -> `medium`, not `xhigh`, unless `overrides={'high':'xhigh'}`
   - do not globally set `agent.reasoning_effort: xhigh`; use `agent.reasoning_overrides` per model or model-aware `CustomProfile`
   - llama.cpp error `Unexpected reasoning effort high. Supported types are xhigh (default), medium, and low.`
   - `_REASONING_LEVEL_REJECTION_MARKERS` currently misses `supported types are`, `unexpected reasoning effort`, `supported values include`, `supported levels are`
   - `_reasoning_effort_rejected` retry once without `reasoning_effort`
15. `master.sh` separate local launcher:
   - `memory_pressure` low free `<25` `Continue anyway? (y/N)`
   - `preflight_memory_check`, `kill_conflicting_processes`, `k`, `x`, `Press Enter`
   - `kill_conflicting_processes` stops llama-server/sd-server; `x` exits menu but may leave model running
   - `FLUX.3-Image-Klein-Q6_K` `sd-server :7860`, not local LLM `:8080`, not synced
   - `LFM2.5-8B-A1B-Hermes-GTAPv3` ctx `128k` actual `n_ctx=128000`
   - `Holo-3.1-4B-Q6_K` ctx `256k` actual `n_ctx=262144`; after LFM→Holo no stale LFM name
16. Only validate syntax: `sh -n`, `python3 -m py_compile`. Do not test.
```

## Minimal redo commands

```sh
cd /path/to/hermes_auto_backup
sh restore.sh "$HOME/.hermes" "$HOME/.local/bin"
export PATH="$HOME/.local/bin:$PATH"
export HERMES_HOME="$HOME/.hermes"
export HERMES_BIN="$HOME/.local/bin/hermes"
export HERMES_AGENT_BIN="$HOME/.hermes/hermes-agent/.hermes/bin/hermes"
export REMOTE_BASE_URL="http://<REMOTE_HOST>:8080/v1"
export LOCAL_BASE_URL="http://localhost:8080/v1"
hermes_auto.sh
```
