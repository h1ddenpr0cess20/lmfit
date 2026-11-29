"""Finding and running llama.cpp's `fit-params` tool."""

import os
import re
import shlex
import shutil
import subprocess
from pathlib import Path

from .errors import LmfitError

# Current llama.cpp (llama.app installer, winget, brew ...) ships one `llama`
# command: `llama serve`, `llama cli`, and the hidden `llama fit-params`.
# Older builds ship separate binaries: llama-server, llama-fit-params, ...
UNIFIED_NAMES = ["llama", "llama.exe"]
LEGACY_NAMES = ["llama-fit-params", "llama-fit-params.exe"]
LEGACY_SIBLINGS = ["llama-server", "llama-cli"]


def _install_dirs():
    """Places llama.cpp usually lives besides PATH."""
    home = Path.home()
    dirs = [home / ".llama" / "bin", home / ".local" / "bin", home / "bin",
            Path("/opt/homebrew/bin"), Path("/usr/local/bin"), Path("/usr/bin"),
            Path("/home/linuxbrew/.linuxbrew/bin"), home / ".nix-profile" / "bin"]
    local = os.environ.get("LOCALAPPDATA")
    if local:
        dirs += [Path(local) / "llama" / "bin", Path(local) / "llama",
                 Path(local) / "Programs" / "llama", Path(local) / "Microsoft" / "WinGet" / "Links"]
        dirs += Path(local, "Microsoft", "WinGet", "Packages").glob("ggml.llamacpp*")
    dirs.append(home / "scoop" / "apps" / "llama.cpp" / "current")
    for root in [home, *[d for d in home.glob("*") if d.is_dir() and not d.name.startswith(".")]]:
        for repo in list(root.glob("llama.cpp*")) + list(root.glob("llama-b*")):
            dirs += [repo, repo / "bin", *repo.glob("build*/bin"), *repo.glob("build*/bin/Release")]
    return dirs


def _unified_has_fit(exe):
    """True if this `llama` is llama.cpp's and has the fit-params subcommand."""
    try:
        r = subprocess.run([str(exe), "help", "all"], capture_output=True, text=True, timeout=20)
        return "fit-params" in (r.stdout + r.stderr)
    except (OSError, subprocess.SubprocessError):
        return False


def list_gpus(cmd):
    """Ask this llama.cpp build which GPUs it can use (`--list-devices`)."""
    try:
        r = subprocess.run(cmd + ["--list-devices"], capture_output=True, text=True, timeout=60,
                           cwd=str(Path(cmd[0]).parent))
    except (OSError, subprocess.SubprocessError):
        return []
    gpus = []
    for line in r.stdout.splitlines():
        m = re.match(r"\s+(\S+): (.*)$", line)
        if m:
            gpus.append(f"{m.group(1)}: {m.group(2)}")
    return gpus


def find_fit_command(explicit):
    """Return (command, gpus, all builds checked as [(path, gpus)])."""
    def as_cmd(path):
        name = path.name.lower()
        if name in ("llama", "llama.exe"):
            return [str(path), "fit-params"] if _unified_has_fit(path) else None
        return [str(path)]

    cands = []
    if explicit:
        p = Path(explicit).expanduser()
        cands += [p / n for n in UNIFIED_NAMES + LEGACY_NAMES] if p.is_dir() else [p]
    if os.environ.get("LLAMA_FIT_PARAMS"):
        cands.append(Path(os.environ["LLAMA_FIT_PARAMS"]))
    # every copy on PATH, in PATH order (not just the first one)
    for d in os.environ.get("PATH", "").split(os.pathsep):
        if d:
            cands += [Path(d) / n for n in UNIFIED_NAMES + LEGACY_NAMES]
    for tool in LEGACY_SIBLINGS:  # old installs: next to llama-server
        w = shutil.which(tool)
        if w:
            for d in {Path(w).parent, Path(w).resolve().parent}:
                cands += [d / n for n in LEGACY_NAMES]
    if not explicit:
        for d in [Path(__file__).resolve().parent, Path(__file__).resolve().parent.parent] + _install_dirs():
            cands += [d / n for n in UNIFIED_NAMES + LEGACY_NAMES]

    checked, seen = [], set()
    for c in cands:
        try:
            if not c.is_file():
                continue
            real = c.resolve()  # real location, so its GPU backend libraries are found
        except OSError:
            continue
        if real in seen:
            continue
        seen.add(real)
        cmd = as_cmd(real)
        if not cmd:
            continue
        gpus = list_gpus(cmd)
        checked.append((real, gpus))
        if gpus:
            return cmd, gpus, checked
    return None, [], checked


def run_fit(prefix, model_path, o, extra=()):
    # Pass only what the user asked for; everything else is llama.cpp's own default,
    # so this is exactly `llama serve --fit on` with the same arguments.
    cmd = prefix + ["-m", str(Path(model_path).resolve())]
    for flag, val in (("--fit-target", o.fit_target), ("--fit-ctx", o.fit_ctx), ("-fa", o.flash_attn),
                      ("-ctk", o.cache_type_k), ("-ctv", o.cache_type_v), ("-b", o.batch), ("-ub", o.ubatch)):
        if val is not None:
            cmd += [flag, str(val)]
    if o.ctx:
        cmd += ["-c", str(o.ctx)]
    cmd += list(extra)
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(Path(prefix[0]).parent))
    log = r.stderr
    lines = [l for l in r.stdout.splitlines() if l.strip()]
    if r.returncode != 0 or not lines:
        raise LmfitError(f"llama.cpp fit failed (exit code {r.returncode}). Its log:\n{log.strip()}")
    return cmd, lines[-1].strip(), log


def parse_fit_args(line):
    toks = shlex.split(line, posix=True)
    out = {"c": None, "ngl": None, "ts": None, "ot": []}
    i = 0
    while i < len(toks):
        t = toks[i]
        v = toks[i + 1] if i + 1 < len(toks) else ""
        if t in ("-c", "--ctx-size"):
            out["c"] = int(v); i += 2
        elif t in ("-ngl", "--n-gpu-layers", "--gpu-layers"):
            out["ngl"] = int(v); i += 2
        elif t in ("-ts", "--tensor-split"):
            out["ts"] = [float(x) for x in v.split(",")]; i += 2
        elif t in ("-ot", "--override-tensor"):
            # "pattern=BUFFER,pattern=BUFFER": split at the commas that end a buffer name
            for pat, buft in re.findall(r"(.+?)=([^,=]+)(?:,|$)", v):
                out["ot"].append((pat, buft))
            i += 2
        else:
            i += 1
    return out
