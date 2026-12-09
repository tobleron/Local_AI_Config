"""Sync live llama.cpp models + real n_ctx into Hermes config without replacing config.yaml.

Called by ~/.local/bin/hermes_auto.sh before exec'ing hermes. Best-effort; never raises.
"""
from __future__ import annotations

import copy
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

try:
    from hermes_cli.config import get_compatible_custom_providers, load_config, save_config
    from hermes_constants import get_config_path, get_hermes_home
except Exception:  # pragma: no cover
    get_compatible_custom_providers = None
    load_config = None
    save_config = None
    get_config_path = None
    get_hermes_home = None

CONTEXT_KEYS = (
    "n_ctx",
    "context_length",
    "context_window",
    "context_size",
    "max_context_length",
    "max_position_embeddings",
    "max_model_len",
    "max_input_tokens",
    "max_sequence_length",
    "max_seq_len",
    "ctx_size",
)
LOADED_STATES = {"loaded", "ready"}
DEFAULT_LOCAL_URL = "http://localhost:8080/v1"
DEFAULT_REMOTE_URL = "http://<REMOTE_HOST>:8080/v1"

# Option 2: probe which reasoning-effort levels a model's chat template accepts and pin a
# valid one per model via agent.reasoning_overrides, so the custom profile never sends a
# level the template 500s on ("Conflicting thinking settings"). Best-effort; never raises.
PROBE_CANDIDATES = ("none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra")
PROBE_CACHE_TTL_S = 24 * 60 * 60


def _positive_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        n = int(value)
    except (TypeError, ValueError):
        return None
    return n if n > 0 else None


def _read_json(url: str, timeout: float = 1.5) -> dict | None:
    req = urllib.request.Request(url, headers={"User-Agent": "hermes-auto-model-sync"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.load(resp)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _reasoning_cache_path() -> Path:
    home = os.environ.get("HERMES_HOME") or str(Path.home() / ".hermes")
    return Path(home) / "reasoning_efforts_cache.json"


def _load_reasoning_cache() -> dict:
    try:
        data = json.loads(_reasoning_cache_path().read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_reasoning_cache(cache: dict) -> None:
    try:
        _reasoning_cache_path().write_text(json.dumps(cache), encoding="utf-8")
    except Exception:
        pass


def _probe_reasoning_effort(api_url: str, model: str, effort: str, timeout: float = 25.0) -> bool | None:
    """True when the model's chat template accepts ``effort`` (HTTP 2xx), False on an
    explicit 4xx/5xx, None when the server is unreachable (so we never pin a bad guess)."""
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": "ping"}],
        "max_tokens": 1,
        "reasoning_effort": effort,
    }).encode("utf-8")
    req = urllib.request.Request(
        _server_root(api_url) + "/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json", "User-Agent": "hermes-auto-model-sync"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return 200 <= resp.status < 300
    except urllib.error.HTTPError:
        return False
    except Exception:
        return None


def _choose_reasoning_effort(api_url: str, model: str, preferred: str) -> str | None:
    """First accepted level in preference order (the global effort first, then a sane
    descending ladder), or None when nothing is accepted / the server is unreachable."""
    order: list[str] = []
    for cand in (preferred, "none", "medium", "low", "high", "minimal", "max", "xhigh", "ultra"):
        if cand and cand not in order:
            order.append(cand)
    for cand in order:
        if cand not in PROBE_CANDIDATES:
            continue
        if _probe_reasoning_effort(api_url, model, cand):
            return cand
    return None


def _route_model_ids(api_url: str) -> list[str]:
    data = _read_json(_server_root(api_url) + "/v1/models")
    if not data:
        data = _read_json(_server_root(api_url) + "/models")
    if not data:
        return []
    models = data.get("data") or data.get("models") or []
    if not isinstance(models, list):
        return []
    ids: list[str] = []
    for entry in models:
        if not _is_loaded(entry):
            continue
        mid = _model_id(entry)
        if mid and mid not in ids:
            ids.append(mid)
    return ids


def _sync_reasoning_overrides(cfg: dict, model: dict, urls: list[str]) -> bool:
    """Probe each discovered model and pin a valid effort into agent.reasoning_overrides.
    Returns True when the config changed. Cached per model for PROBE_CACHE_TTL_S."""
    preferred = _clean(model.get("reasoning_effort")) if isinstance(model, dict) else ""
    agent_cfg = cfg.get("agent")
    if not isinstance(agent_cfg, dict):
        agent_cfg = {}
        cfg["agent"] = agent_cfg
    overrides = agent_cfg.get("reasoning_overrides")
    if not isinstance(overrides, dict):
        overrides = {}
    cache = _load_reasoning_cache()
    now = time.time()
    changed = False
    seen_urls: list[str] = []
    for url in urls:
        if not url or url in seen_urls:
            continue
        seen_urls.append(url)
        for mid in _route_model_ids(url):
            entry = cache.get(mid) if isinstance(cache.get(mid), dict) else None
            chosen = None
            if entry and (now - float(entry.get("ts", 0) or 0)) < PROBE_CACHE_TTL_S:
                chosen = entry.get("effort")
            else:
                chosen = _choose_reasoning_effort(url, mid, preferred)
                if chosen is not None:
                    cache[mid] = {"effort": chosen, "ts": now, "base_url": url}
            if chosen and overrides.get(mid) != chosen:
                overrides[mid] = chosen
                changed = True
    if changed:
        agent_cfg["reasoning_overrides"] = overrides
    _save_reasoning_cache(cache)
    return changed


def _context_from_obj(obj: Any, *, include_train: bool = False) -> int | None:
    if not isinstance(obj, dict):
        return None
    for key in CONTEXT_KEYS:
        ctx = _positive_int(obj.get(key))
        if ctx is not None:
            return ctx
    meta = obj.get("meta")
    if isinstance(meta, dict):
        for key in CONTEXT_KEYS:
            ctx = _positive_int(meta.get(key))
            if ctx is not None:
                return ctx
    nested = obj.get("default_generation_settings")
    if isinstance(nested, dict):
        for key in CONTEXT_KEYS:
            ctx = _positive_int(nested.get(key))
            if ctx is not None:
                return ctx
    if include_train:
        for source in (obj, meta if isinstance(meta, dict) else {}, nested if isinstance(nested, dict) else {}):
            ctx = _positive_int(source.get("n_ctx_train"))
            if ctx is not None:
                return ctx
    text_cfg = obj.get("text_config")
    if isinstance(text_cfg, dict):
        ctx = _context_from_obj(text_cfg, include_train=include_train)
        if ctx is not None:
            return ctx
    return None


def _read_model_config(model_id: str) -> dict[str, Any] | None:
    """Read config.json from a local model directory, if present."""
    if not model_id:
        return None
    try:
        path = Path(model_id).expanduser()
    except Exception:
        return None
    candidates: list[Path] = []
    if path.is_dir():
        candidates.append(path / "config.json")
    elif path.name == "config.json" and path.is_file():
        candidates.append(path)
    for cfg_path in candidates:
        try:
            obj = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def _context_from_model_dir(model_id: str) -> int | None:
    """Read context metadata from local MLX/HF model config.json."""
    cfg = _read_model_config(model_id)
    if cfg is None:
        return None
    return _context_from_obj(cfg, include_train=True)


def _is_mlx_model(entry: dict[str, Any], model_id: str) -> bool:
    """Detect spark-mlx-server / MLX-format models, not just llama.cpp GGUF."""
    haystack = " ".join(
        str(x)
        for x in (
            model_id,
            entry.get("id"),
            entry.get("name"),
            entry.get("model"),
            entry.get("model_type"),
            entry.get("format"),
            entry.get("owned_by"),
            entry.get("system_fingerprint"),
        )
        if x is not None
    ).lower()
    if "mlx" in haystack or "spark2_5" in haystack or "spark-mlx" in haystack:
        return True
    cfg = _read_model_config(model_id)
    if cfg is not None:
        model_type = str(cfg.get("model_type") or "").lower()
        if model_type == "spark2_5" or "mlx" in model_type:
            return True
        quant = cfg.get("quantization") or cfg.get("quantization_config")
        if isinstance(quant, dict) and str(quant.get("mode") or "").lower() == "affine":
            try:
                if (Path(model_id).expanduser() / "model.safetensors").exists():
                    return True
            except Exception:
                pass
    return False


def _server_root(api_url: str) -> str:
    root = (api_url or "").strip().rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3].rstrip("/")
    return root


def _props_context(api_url: str, model: str) -> int | None:
    root = _server_root(api_url)
    quoted = urllib.parse.quote(model, safe="")
    for suffix in (f"/props?model={quoted}&autoload=false", f"/v1/props?model={quoted}&autoload=false"):
        props = _read_json(root + suffix)
        if not props:
            continue
        ctx = _context_from_obj(props, include_train=False)
        if ctx is not None:
            return ctx
    return None


def _model_id(entry: Any) -> str | None:
    if not isinstance(entry, dict):
        return None
    mid = entry.get("id") or entry.get("name") or entry.get("model")
    return str(mid) if mid else None


def _is_loaded(entry: Any) -> bool:
    if not isinstance(entry, dict):
        return False
    status = entry.get("status")
    if isinstance(status, dict):
        value = status.get("value") or status.get("state")
        if value is not None:
            return str(value).strip().lower() in LOADED_STATES
    if isinstance(status, str) and status.strip():
        return status.strip().lower() in LOADED_STATES
    # llama.cpp servers without router status expose only currently served models.
    return True


def _norm_url(url: Any) -> str:
    return str(url or "").strip().rstrip("/").lower()


def _same_url(a: Any, b: Any) -> bool:
    return bool(_norm_url(a)) and _norm_url(a) == _norm_url(b)


def _norm_route_url(url: Any) -> str:
    norm = _norm_url(url)
    if not norm:
        return ""
    parsed = urllib.parse.urlsplit(norm)
    host = parsed.hostname
    if host in {"127.0.0.1", "localhost", "::1"}:
        netloc = f"localhost:{parsed.port}" if parsed.port else "localhost"
        return urllib.parse.urlunsplit((parsed.scheme, netloc, parsed.path, parsed.query, ""))
    return norm


def _same_route_url(a: Any, b: Any) -> bool:
    return bool(_norm_route_url(a)) and _norm_route_url(a) == _norm_route_url(b)


def _clean(value: Any) -> str:
    return str(value or "").strip()


def _aliases(cfg: dict) -> dict:
    model = cfg.setdefault("model", {})
    if not isinstance(model, dict):
        return {}
    aliases = model.setdefault("aliases", {})
    return aliases if isinstance(aliases, dict) else {}


def _sync_alias(cfg: dict, alias_name: str, provider: str, base_url: str, model_id: str, ctx: int) -> None:
    aliases = _aliases(cfg)
    alias = aliases.get(alias_name)
    if not isinstance(alias, dict):
        alias = {}
        aliases[alias_name] = alias
    alias["provider"] = provider
    alias["base_url"] = base_url
    alias["model"] = model_id
    alias["context_length"] = ctx


def _sync_custom_provider(
    cfg: dict,
    provider_name: str,
    base_url: str,
    rows: list[tuple[str, int]],
    active_model: str,
    active_ctx: int,
) -> None:
    providers = cfg.get("custom_providers")
    if not isinstance(providers, list):
        providers = []
        cfg["custom_providers"] = providers
    target = None
    for entry in providers:
        if isinstance(entry, dict) and _clean(entry.get("name")) == provider_name:
            target = entry
            break
    if target is None:
        for entry in providers:
            if isinstance(entry, dict) and _same_url(entry.get("base_url") or entry.get("url"), base_url):
                target = entry
                break
    if target is None:
        target = {"name": provider_name, "base_url": base_url}
        providers.append(target)
    target["name"] = _clean(target.get("name")) or provider_name
    target["base_url"] = base_url
    target["model"] = active_model
    target["models"] = {mid: {"context_length": ctx} for mid, ctx in rows}
    target["models_discovered"] = True
    if len(rows) == 1:
        target["context_length"] = active_ctx
    else:
        target.pop("context_length", None)


def _model_default_on_route(cfg: dict, base_url: str, provider_names: set[str]) -> bool:
    model = cfg.get("model")
    if not isinstance(model, dict):
        return False
    if not _same_route_url(model.get("base_url"), base_url):
        return False
    provider = _clean(model.get("provider")).lower()
    return not provider or provider in provider_names


def _sync_endpoint(cfg: dict, *, api_url: str, provider_name: str, alias_name: str | None,
                   update_model_default: bool, provider_names: set[str], alias_provider: str) -> bool:
    data = _read_json(_server_root(api_url) + "/v1/models")
    if not data:
        data = _read_json(_server_root(api_url) + "/models")
    if not data:
        return False
    models = data.get("data") or data.get("models") or []
    if not isinstance(models, list):
        return False

    rows: list[tuple[str, int]] = []
    for entry in models:
        if not _is_loaded(entry):
            continue
        mid = _model_id(entry)
        if not mid:
            continue
        props_ctx = _props_context(api_url, mid)
        model_ctx = _context_from_obj(entry, include_train=False)
        model_ctx_train = _context_from_obj(entry, include_train=True)
        # spark-mlx-server's /v1/models has no n_ctx. Read MLX config.json,
        # especially max_position_embeddings, from the local model directory.
        model_dir_ctx = _context_from_model_dir(mid)
        ctx = props_ctx or model_ctx or model_ctx_train or model_dir_ctx
        if ctx is None:
            continue
        rows.append((mid, ctx))

    if not rows:
        return False

    # Stable order; do not silently choose an unloaded router-launchable model.
    rows.sort(key=lambda item: item[0].lower())
    active_model, active_ctx = rows[0]

    is_mlx_local = alias_name == "local" and any(
        _is_mlx_model(entry, _model_id(entry) or "")
        for entry in models
        if isinstance(entry, dict)
    )
    effective_provider_name = "mlx-local" if is_mlx_local else provider_name
    _sync_custom_provider(cfg, effective_provider_name, api_url, rows, active_model, active_ctx)
    if alias_name:
        _sync_alias(cfg, alias_name, alias_provider, api_url, active_model, active_ctx)

    if update_model_default and _model_default_on_route(cfg, api_url, provider_names):
        model = cfg.setdefault("model", {})
        if isinstance(model, dict):
            row_map = dict(rows)
            current = _clean(model.get("default"))
            if current not in row_map:
                model["default"] = active_model
                model["context_length"] = active_ctx
            else:
                model["context_length"] = row_map[current]
    return True


def _config_path() -> Path:
    if get_config_path is not None:
        try:
            return Path(get_config_path())
        except Exception:
            pass
    home = os.environ.get("HERMES_HOME") or str(Path.home() / ".hermes")
    return Path(home) / "config.yaml"


def main() -> None:
    if load_config is None or save_config is None:
        return
    try:
        cfg = load_config()
        if not isinstance(cfg, dict):
            return
        original_cfg = copy.deepcopy(cfg)

        model = cfg.get("model") if isinstance(cfg.get("model"), dict) else {}
        aliases = model.get("aliases") if isinstance(model.get("aliases"), dict) else {}
        remote_alias = aliases.get("remote") if isinstance(aliases.get("remote"), dict) else {}
        local_alias = aliases.get("local") if isinstance(aliases.get("local"), dict) else {}

        remote_url = _clean(
            os.environ.get("REMOTE_BASE_URL")
            or remote_alias.get("base_url")
            or model.get("base_url")
            or DEFAULT_REMOTE_URL
        )
        if not remote_url.endswith("/v1"):
            remote_url = _server_root(remote_url) + "/v1"

        local_url = _clean(os.environ.get("LOCAL_BASE_URL") or local_alias.get("base_url") or DEFAULT_LOCAL_URL)
        if not local_url.endswith("/v1"):
            local_url = _server_root(local_url) + "/v1"

        remote_providers = {"llama.cpp", "custom", "llamacpp", "llama-cpp"}
        local_providers = {"llama.cpp-local", "mlx-local", "custom", "llamacpp", "llama-cpp", "llama.cpp"}

        changed_remote = _sync_endpoint(
            cfg,
            api_url=remote_url,
            provider_name="llama.cpp",
            alias_name="remote",
            update_model_default=True,
            provider_names=remote_providers,
            alias_provider="custom",
        )
        changed_local = _sync_endpoint(
            cfg,
            api_url=local_url,
            provider_name="llama.cpp-local",
            alias_name="local",
            update_model_default=True,
            provider_names=local_providers,
            alias_provider="custom",
        )

        # If model.base_url points to another custom/llama.cpp server, sync it too.
        changed_custom_default = False
        default_url = _clean(model.get("base_url"))
        default_provider = _clean(model.get("provider")).lower()
        all_local_providers = remote_providers | local_providers
        if (
            default_url
            and (not default_provider or default_provider in all_local_providers)
            and not _same_route_url(default_url, remote_url)
            and not _same_route_url(default_url, local_url)
        ):
            if not default_url.endswith("/v1"):
                default_url = _server_root(default_url) + "/v1"
            changed_custom_default = _sync_endpoint(
                cfg,
                api_url=default_url,
                provider_name=_clean(model.get("provider")) or "llama.cpp",
                alias_name=None,
                update_model_default=True,
                provider_names=all_local_providers,
                alias_provider="custom",
            )

        # Option 2: probe each discovered model's accepted reasoning efforts and pin a
        # valid one per model so the custom profile never sends a level the template 500s on.
        changed_reasoning = False
        if _clean(os.environ.get("HERMES_AUTO_PROBE_REASONING", "1")).lower() not in {"0", "false", "off", "no"}:
            changed_reasoning = _sync_reasoning_overrides(
                cfg, model if isinstance(model, dict) else {}, [remote_url, local_url, default_url]
            )

        if not (changed_remote or changed_local or changed_custom_default or changed_reasoning) or cfg == original_cfg:
            return

        cfg_path = _config_path()
        backup = cfg_path.with_name(cfg_path.name + ".bak-hermes-auto")
        try:
            if cfg_path.exists():
                shutil.copy2(cfg_path, backup)
        except Exception:
            pass
        save_config(cfg)
    except Exception:
        return


if __name__ == "__main__":
    try:
        main()
    except Exception:
        pass
