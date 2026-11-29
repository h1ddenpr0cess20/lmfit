"""Saved settings: the last-used options and named presets."""

import json
import os
import sys
from dataclasses import asdict, fields
from pathlib import Path

from .core import FitOptions


def config_path():
    if os.environ.get("LMFIT_CONFIG"):
        return Path(os.environ["LMFIT_CONFIG"])
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / "lmfit" / "config.json"


def options_to_dict(o):
    return asdict(o)


def options_from_dict(d):
    names = {f.name for f in fields(FitOptions)}
    return FitOptions(**{k: v for k, v in (d or {}).items() if k in names})


def load(path=None):
    try:
        data = json.loads((path or config_path()).read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save(data, path=None):
    p = path or config_path()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data, indent=2))
        return True
    except OSError:
        return False
