# Work Log — Local_AI_Config

Chronological record of how this repo was assembled. Newest at the bottom.

## Conventions

- **Masking:** hosts appear as `<REMOTE_HOST>` (desktop) or `<HOST>` (laptop); home paths as `${HOME}`.
  `127.0.0.1`/`localhost` are kept. No passwords, keys or real addresses.
- **Scope:** only models **currently served in each machine's menu** are included. Outdated/removed
  models, model binaries, engine trees, logs and benchmark outputs are excluded.
- **Layout:** `desktop/<device>/` (x86), `laptop/<device>/` (Apple Silicon/MLX),
  `hermes_cli_custom_config/` (Hermes CLI tooling).

## 1. Repo created

- Public repo with README, MIT `LICENSE` and a generic `.gitignore`.

## 2. Hermes CLI custom config (`hermes_cli_custom_config/`)

- Added `hermes_auto.sh` (launcher: sync + `exec hermes`), `sync_hermes_models.py`,
  `sync_local_alias.py`, `config.yaml.example`, `README.md`, `INSTALL.md`, `restore.sh`, `PROMPT.md`.
- **Investigated "trying to reconnect" on the Qwen4 endpoint.** Root cause was **not** a network
  issue: the Qwen4 chat template returns HTTP 500 for any `reasoning_effort` other than
  `none`/`off` (`Conflicting thinking settings`), and the `custom` provider profile attached a
  graded top-level `reasoning_effort` to every request.
- **Fix (implemented):** `sync_hermes_models.py` probes each discovered model's accepted
  `reasoning_effort` (1-token request per candidate level) and pins the first valid one into
  `agent.reasoning_overrides.<model>`. Cached in `~/.hermes/reasoning_efforts_cache.json`
  (24h TTL); disable with `HERMES_AUTO_PROBE_REASONING=0`.
- **Deferred:** restricting the interactive `/reasoning` picker to valid options needs a
  hermes-agent core patch (`VALID_REASONING_EFFORTS`, `_picker_reasoning_rows`,
  `_parse_reasoning_config`, `route_supported_efforts`).

## 3. Desktop device — `desktop/ryzen5700x-rtx3060/`

- Hardware: AMD Ryzen 7 5700X (8C/16T), 62 GiB RAM, RTX 3060 12 GB, 910 GB ext4 root, Arch.
- Engine: `engines/llama.cpp-qwen4` (b12969, `74e7f4465`) required for Qwen4.
- Added 14 optimized launch scripts (current menu models: Holo 5; Qwopus 15–22; Qwen3.8 24–26;
  Ternary 27; Spark 28–30; Qwen4 31) and 14 benchmark/config docs.

## 4. Laptop device — `laptop/macbook-air-m4-16gb/`

- Hardware: MacBook Air (Mac16,12), Apple M4 (4P+6E), 16 GB, macOS.
- Added `master.sh` + 12 current-menu launchers (Gemma4, Nemotron, FLUX, LFM, Holo, Granite ×2,
  Spark GGUF ×2, Spark MLX ×3), 11 benchmark tools + `data/wikitext-2.txt`, and 5 docs.
- `Spark-MLX-LLM/` (third-party, `github.com/XHToken/Spark-MLX-LLM`) linked, not vendored.

## Notes / follow-ups

- Add more devices or older models if they return to a menu.
- Optional: per-model `docs/models/<Model>/` folders and benchmark `results/` summaries.
