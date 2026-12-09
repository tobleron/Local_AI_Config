# hermes_cli_custom_config/ — Hermes CLI against a local endpoint

Custom scripts and an example config I use to run the **Hermes CLI** against my own local
llama.cpp endpoint. Two purposes:

1. **Re-usable after a PC reset** — clone this repo and restore the setup quickly.
2. **Show the workflow** — how I wire Hermes to a self-hosted endpoint.

> **Masked:** the real host is replaced with `<REMOTE_HOST>`. No passwords live here (Hermes keeps
> secrets in `~/.hermes/.env`, which is **not** committed). `127.0.0.1`/`localhost` are kept as-is.

## Files

| File | What it does |
|---|---|
| `hermes_auto.sh` | Launcher: runs the model-sync module, then `exec`s `hermes`. Sets `LOCAL_BASE_URL` / `REMOTE_BASE_URL` (masked). |
| `sync_hermes_models.py` | Best-effort sync of live llama.cpp models + real `n_ctx` into `config.yaml`. Also **probes each model's accepted `reasoning_effort`** and pins a valid one into `agent.reasoning_overrides` (so the custom provider never sends a level the chat template 500s on). |
| `sync_local_alias.py` | Best-effort sync of the `local` alias to whatever is served on `127.0.0.1:8080`. Never touches `model.default`. |
| `config.yaml.example` | Masked example of `~/.hermes/config.yaml` (custom providers, aliases, reasoning overrides). |
| `INSTALL.md` | Step-by-step install (from the `hermes_auto_backup` package). |
| `restore.sh` | One-shot restore helper for a fresh machine. |
| `PROMPT.md` | The prompt/notes used to generate the package. |

## Install / restore

```sh
# 1. Put the scripts on PATH (example)
install -m 0755 hermes_auto.sh ~/.local/bin/hermes_auto.sh

# 2. Copy the example config and edit the masked host
cp config.yaml.example ~/.hermes/config.yaml
# replace <REMOTE_HOST> with your actual host, then set secrets in ~/.hermes/.env (not committed)

# 3. Launch (sync + exec hermes)
hermes_auto.sh
```

## How the reasoning-effort probe works

Some local chat templates (e.g. Qwen4) return **HTTP 500** for any `reasoning_effort` other than
`none`/`off` (`Conflicting thinking settings`). `sync_hermes_models.py` sends a 1-token request per
candidate level and writes the first accepted one to `agent.reasoning_overrides.<model>`. Results are
cached in `~/.hermes/reasoning_efforts_cache.json` (24h TTL). Disable with
`HERMES_AUTO_PROBE_REASONING=0`.

## Notes

- `reasoning_overrides` is the per-model chokepoint (`resolve_reasoning_config`), so the valid level
  applies on CLI, gateway, TUI and cron.
- This does **not** hide invalid options from the interactive `/reasoning` picker — that needs a core
  patch (see the task note in the main README history / `~/Documents`).