"""Talking to LM Studio's `lms` command."""

import json
import shutil
import subprocess


def have_lms():
    return shutil.which("lms") is not None


def loaded_models():
    """Identifiers of models currently loaded in LM Studio, or None if it can't be determined."""
    if not have_lms():
        return None
    try:
        r = subprocess.run(["lms", "ps", "--json"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return parse_ps(r.stdout) if r.returncode == 0 else None


def parse_ps(text):
    text = text.strip()
    if not text:
        return []
    try:
        data = json.loads(text)
    except ValueError:
        return None
    if isinstance(data, dict):
        data = data.get("models", [])
    names = []
    for m in data if isinstance(data, list) else []:
        if isinstance(m, dict):
            names.append(str(m.get("identifier") or m.get("modelKey") or m.get("path") or "?"))
    return names


def unload_all():
    """Unload every model. Returns (ok, output)."""
    try:
        r = subprocess.run(["lms", "unload", "--all"], capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError) as e:
        return False, str(e)
    return r.returncode == 0, (r.stdout + r.stderr).strip()
