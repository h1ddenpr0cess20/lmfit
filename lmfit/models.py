"""Locating GGUF models, mainly inside LM Studio's models folder."""

import json
import re
from pathlib import Path

from .errors import LmfitError


def lmstudio_model_dirs():
    home = Path.home()
    dirs = []
    try:
        d = json.loads((home / ".lmstudio" / "settings.json").read_text()).get("downloadsFolder")
        if d:
            dirs.append(Path(d))
    except Exception:
        pass
    dirs += [home / ".lmstudio" / "models", home / ".cache" / "lm-studio" / "models"]
    out, seen = [], set()
    for d in dirs:  # the settings folder is usually the same as ~/.lmstudio/models
        if d.is_dir() and d.resolve() not in seen:
            seen.add(d.resolve())
            out.append(d)
    return out


def _is_primary_gguf(f):
    """True for model files we should offer: not mmproj, and only the first shard."""
    if f.name.startswith("mmproj"):
        return False
    return not re.search(r"-0000[2-9]-of-|-000[1-9]\d-of-", f.name)


def list_models(models_dir=None):
    """Return [(relative_key, path)] for every model in the LM Studio models folder(s)."""
    dirs = [Path(models_dir)] if models_dir else lmstudio_model_dirs()
    found, seen = [], set()
    for d in dirs:
        if not d.is_dir():
            continue
        for f in d.rglob("*.gguf"):
            if _is_primary_gguf(f) and f.resolve() not in seen:
                seen.add(f.resolve())
                found.append((str(f.relative_to(d)).replace("\\", "/"), f))
    found.sort(key=lambda x: x[0].lower())
    return found


def resolve_model(arg, models_dir=None):
    """Resolve a path, folder, or name fragment to (gguf path, LM Studio model key or None)."""
    p = Path(arg).expanduser()
    if p.is_file():
        return p, None
    if p.is_dir():
        ggufs = sorted(x for x in p.glob("*.gguf") if not x.name.startswith("mmproj"))
        if ggufs:
            return ggufs[0], None
    needle = arg.lower()
    hits = [(key, f) for key, f in list_models(models_dir) if needle in key.lower()]
    if not hits:
        dirs = [Path(models_dir)] if models_dir else lmstudio_model_dirs()
        raise LmfitError(f"No GGUF matching '{arg}' found in: "
                         f"{', '.join(map(str, dirs)) or '(no LM Studio models folder found)'}")
    if len(hits) > 1:
        lines = "\n  ".join(k for k, _ in hits[:30])
        raise LmfitError(f"'{arg}' matches several models; be more specific:\n  {lines}")
    key, f = hits[0]
    return f, key
