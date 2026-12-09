"""Best-effort sync of model.aliases.local to the model currently served on localhost:8080.

Invoked by the ~/.local/bin/hermes shim before every hermes launch. Never raises: a missing
or unreachable local server is a no-op. Only touches the `local` alias block; never model.default
or model.base_url, so the server provider stays the default.
"""
import json
import os
import re
import sys
import urllib.request

CONFIG = os.environ.get("HERMES_CONFIG") or os.path.join(os.environ.get("HERMES_HOME") or os.path.expanduser("~/.hermes"), "config.yaml")
def _server_root(url):
    root = str(url or "").strip().rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3].rstrip("/")
    return root


_local_base = (os.environ.get("LOCAL_BASE_URL") or os.environ.get("LOCAL_URL") or "http://127.0.0.1:8080/v1").strip().rstrip("/")
if not _local_base.endswith("/v1"):
    _local_base = _server_root(_local_base) + "/v1"

LOCAL_URL = _local_base
MODELS_URL = LOCAL_URL + "/models"
PROPS_URL = _server_root(LOCAL_URL) + "/props"


PROPS_URLS = (_server_root(LOCAL_URL) + "/props", _server_root(LOCAL_URL) + "/v1/props")
_CONTEXT_KEYS = (
    "n_ctx", "context_length", "context_window", "context_size",
    "max_context_length", "max_position_embeddings", "max_model_len",
    "max_input_tokens", "max_sequence_length", "max_seq_len", "ctx_size",
)


def _positive_int(value):
    if isinstance(value, bool):
        return None
    try:
        n = int(value)
    except (TypeError, ValueError):
        return None
    return n if n > 0 else None


def _read_json(url):
    try:
        with urllib.request.urlopen(url, timeout=1.5) as r:
            data = json.load(r)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _context_from_obj(obj, *, include_train=False):
    """Context window from a /props or /v1/models object; n_ctx_train last."""
    if not isinstance(obj, dict):
        return None
    for key in _CONTEXT_KEYS:
        ctx = _positive_int(obj.get(key))
        if ctx is not None:
            return ctx
    meta = obj.get("meta")
    if isinstance(meta, dict):
        for key in _CONTEXT_KEYS:
            ctx = _positive_int(meta.get(key))
            if ctx is not None:
                return ctx
    nested = obj.get("default_generation_settings")
    if isinstance(nested, dict):
        for key in _CONTEXT_KEYS:
            ctx = _positive_int(nested.get(key))
            if ctx is not None:
                return ctx
    if include_train:
        for source in (obj, meta if isinstance(meta, dict) else {}, nested if isinstance(nested, dict) else {}):
            ctx = _positive_int(source.get("n_ctx_train"))
            if ctx is not None:
                return ctx
    return None


def _context_from_model_dir(model_id):
    """Read max_position_embeddings from local MLX/HF config.json."""
    if not model_id:
        return None
    try:
        p = os.path.expanduser(str(model_id))
        cfg_path = p if os.path.basename(p) == "config.json" else os.path.join(p, "config.json")
        with open(cfg_path, "r", encoding="utf-8") as f:
            obj = json.load(f)
    except Exception:
        return None
    return _context_from_obj(obj, include_train=True)


def probe():
    data = _read_json(MODELS_URL)
    if not data:
        return None
    models = data.get("data") or data.get("models") or []
    if not models:
        return None
    first = models[0]
    if not isinstance(first, dict):
        return None
    mid = first.get("id") or first.get("name") or first.get("model")
    if not mid:
        return None

    props_ctx = None
    for url in PROPS_URLS:
        props = _read_json(url)
        if not props:
            continue
        props_ctx = _context_from_obj(props, include_train=False)
        if props_ctx is not None:
            break

    model_ctx = _context_from_obj(first, include_train=False)
    model_ctx_train = _context_from_obj(first, include_train=True)
    model_dir_ctx = _context_from_model_dir(mid)
    nctx = props_ctx or model_ctx or model_ctx_train or model_dir_ctx
    return str(mid), nctx


def patch_text(text, mid, nctx):
    """Surgically update the model.aliases.local block. Returns (new_text, changed)."""
    lines = text.split("\n")
    # Find the `local:` key line.
    local_idx = None
    for idx, line in enumerate(lines):
        if re.match(r"^[ \t]*local:[ \t]*$", line):
            local_idx = idx
            break
    if local_idx is None:
        # No local alias block: try to append one under `aliases:`.
        aliases_idx = None
        for idx, line in enumerate(lines):
            if re.match(r"^[ \t]*aliases:[ \t]*$", line):
                aliases_idx = idx
                break
        if aliases_idx is None:
            return text, False
        # detect child indent from existing alias child or default +2
        # find indent of aliases line
        aliases_indent = len(lines[aliases_idx]) - len(lines[aliases_idx].lstrip())
        child_indent = aliases_indent + 2
        # find end of aliases children
        end = aliases_idx + 1
        while end < len(lines):
            ln = lines[end]
            if ln.strip() == "":
                end += 1
                continue
            ind = len(ln) - len(ln.lstrip())
            if ind <= aliases_indent:
                break
            end += 1
        # build new block
        block = [
            " " * child_indent + "local:",
            " " * (child_indent + 2) + "provider: custom",
            " " * (child_indent + 2) + "base_url: " + LOCAL_URL,
            " " * (child_indent + 2) + "model: " + mid,
        ]
        if nctx is not None:
            block.append(" " * (child_indent + 2) + "context_length: " + str(nctx))
        # insert before trailing blanks? insert at end of children (end points at dedent or eof)
        # Back up over trailing blank lines we may have consumed
        insert_at = end
        new_lines = lines[:insert_at] + block + lines[insert_at:]
        return "\n".join(new_lines), True

    local_indent = len(lines[local_idx]) - len(lines[local_idx].lstrip())
    child_indent = local_indent + 2

    changed = False
    k = local_idx + 1
    # track whether model/context lines exist
    has_model = False
    has_ctx = False
    has_provider = False
    has_base = False
    # First pass: edit existing child lines
    while k < len(lines):
        line = lines[k]
        if line.strip() == "":
            k += 1
            continue
        indent = len(line) - len(line.lstrip())
        if indent <= local_indent:
            break
        if re.match(r"^[ \t]*model:[ \t]*", line):
            new = re.sub(r"^([ \t]*model:[ \t]*).*$", lambda m: m.group(1) + mid, line)
            if new != line:
                lines[k] = new
                changed = True
            has_model = True
        elif re.match(r"^[ \t]*context_length:[ \t]*", line):
            if nctx is not None:
                new = re.sub(r"^([ \t]*context_length:[ \t]*).*$", lambda m: m.group(1) + str(nctx), line)
                if new != line:
                    lines[k] = new
                    changed = True
            has_ctx = True
        elif re.match(r"^[ \t]*provider:[ \t]*", line):
            new = re.sub(r"^([ \t]*provider:[ \t]*).*$", lambda m: m.group(1) + "custom", line)
            if new != line:
                lines[k] = new
                changed = True
            has_provider = True
        elif re.match(r"^[ \t]*base_url:[ \t]*", line):
            new = re.sub(r"^([ \t]*base_url:[ \t]*).*$", lambda m: m.group(1) + LOCAL_URL, line)
            if new != line:
                lines[k] = new
                changed = True
            has_base = True
        k += 1
    # end of block index
    block_end = k
    # Insert missing keys (model, context_length, provider, base_url) before block_end
    additions = []
    if not has_provider:
        additions.append(" " * child_indent + "provider: custom")
        changed = True
    if not has_base:
        additions.append(" " * child_indent + "base_url: " + LOCAL_URL)
        changed = True
    if not has_model:
        additions.append(" " * child_indent + "model: " + mid)
        changed = True
    if nctx is not None and not has_ctx:
        additions.append(" " * child_indent + "context_length: " + str(nctx))
        changed = True
    if additions:
        lines[block_end:block_end] = additions
    return "\n".join(lines), changed


def main():
    res = probe()
    if not res:
        return
    mid, nctx = res

    try:
        with open(CONFIG, "r", encoding="utf-8") as f:
            text = f.read()
    except Exception:
        return

    new_text, changed = patch_text(text, mid, nctx)
    if not changed:
        return
    try:
        with open(CONFIG, "w", encoding="utf-8") as f:
            f.write(new_text)
    except Exception:
        return


if __name__ == "__main__":
    try:
        main()
    except Exception:
        pass
