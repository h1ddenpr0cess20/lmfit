"""High-level API: resolve a model, run llama.cpp's fit, translate to LM Studio settings."""

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from .errors import LmfitError
from .gguf import Layout
from .llama import find_fit_command, parse_fit_args, run_fit
from .models import resolve_model
from .translate import translate


@dataclass
class FitOptions:
    """Mirrors the llama.cpp options that matter for the fit. None = llama.cpp default."""
    model: str = ""
    llama_bin: Optional[str] = None
    fit_target: Optional[str] = None
    fit_ctx: Optional[int] = None
    ctx: Optional[int] = None
    flash_attn: Optional[str] = None
    cache_type_k: Optional[str] = None
    cache_type_v: Optional[str] = None
    batch: Optional[int] = None
    ubatch: Optional[int] = None
    models_dir: Optional[str] = None
    extra: List[str] = field(default_factory=list)
    include_mmproj: bool = True


@dataclass
class FitResult:
    model_name: str
    file: Path
    arch: str
    n_layer: int
    is_moe: bool
    llama_bin: str
    gpus: List[str]
    skipped_builds: List[str]
    llama_cpp_command: List[str]
    llama_cpp_fit: str
    context_length: int
    gpu_offload_layers: int
    moe_layers_on_cpu: int
    expert_layers_on_cpu: int
    notes: List[str]
    fit_log: List[str]
    lms_command: List[str]

    def to_dict(self):
        return {"model": self.model_name, "file": str(self.file), "n_layer": self.n_layer,
                "moe": self.is_moe, "llama_cpp_fit": self.llama_cpp_fit,
                "lmstudio": {"context_length": self.context_length,
                             "gpu_offload_layers": self.gpu_offload_layers,
                             "moe_layers_on_cpu": self.moe_layers_on_cpu,
                             "expert_layers_on_cpu": self.expert_layers_on_cpu},
                "notes": self.notes, "lms_command": self.lms_command, "fit_log": self.fit_log}


def build_lms_command(model_ref, gpu_layers, n_layer, context_length):
    if gpu_layers >= n_layer:
        gpu = "max"
    elif gpu_layers == 0:
        gpu = "off"
    else:
        gpu = f"{gpu_layers / n_layer:.4f}"
    return ["lms", "load", model_ref, "--gpu", gpu, "--context-length", str(context_length), "-y"]


def find_mmproj(model_path):
    """Largest mmproj*.gguf next to the model, or None."""
    files = sorted(Path(model_path).parent.glob("mmproj*.gguf"), key=lambda f: f.stat().st_size)
    return files[-1] if files else None


def target_with_mmproj(fit_target, mmproj_bytes, n_gpus=1):
    """Add the projector's size (MiB) to the first device's fit target (llama.cpp default is 1024).

    A single value applies to every GPU in llama.cpp, so it is spread out first.
    """
    extra = -(-mmproj_bytes // (1024 * 1024))
    parts = [p.strip() for p in str(fit_target).split(",")] if fit_target else ["1024"]
    if len(parts) == 1:
        parts = parts * max(1, n_gpus)
    parts[0] = str(int(parts[0]) + extra)
    return ",".join(parts)


def run_fit_for_model(o: FitOptions, on_log=None, cancel=None) -> FitResult:
    if not o.model:
        raise LmfitError("No model selected.")
    path, model_key = resolve_model(o.model, o.models_dir)

    fit_cmd, gpus, checked = find_fit_command(o.llama_bin)
    if not fit_cmd:
        if not checked:
            raise LmfitError(
                "Couldn't find llama.cpp (`llama` with fit-params, or `llama-fit-params`).\n"
                "Set the path to the llama you run `llama serve` with (--llama-bin).")
        lines = "\n".join(f"  {p}: no GPU" for p, _ in checked)
        raise LmfitError(
            "No llama.cpp build on this machine can see a GPU, so a fit would only size for system RAM.\n"
            f"Checked:\n{lines}\n"
            "Set the path to the llama you run `llama serve --fit on` with (--llama-bin).\n"
            "Find it with:  command -v llama   (or `which -a llama` to see every copy)")

    layout = Layout(path)
    notes_pre = []
    mmproj = find_mmproj(path)
    if mmproj is not None:
        if o.include_mmproj:
            try:
                o = dataclasses.replace(o, fit_target=target_with_mmproj(o.fit_target, mmproj.stat().st_size, len(gpus)))
                notes_pre.append(f"Vision projector {mmproj.name} found: its size was added to the fit target "
                                 f"on the first GPU (--fit-target {o.fit_target}).")
            except ValueError:
                notes_pre.append("Vision projector found, but --fit-target isn't plain MiB numbers, "
                                 "so its size was not added.")
        else:
            notes_pre.append("This model has a vision projector (mmproj) that was not counted in the fit.")
    cmd, line, log = run_fit(fit_cmd, path, o, o.extra, on_log=on_log, cancel=cancel)
    fit = parse_fit_args(line)
    lm, notes = translate(fit, layout)
    notes = notes_pre + notes
    fit_log = [l for l in log.splitlines() if "llama_params_fit" in l or "memory breakdown" in l]
    lms = build_lms_command(model_key or str(path), lm["gpu_offload_layers"], layout.n_layer,
                            lm["context_length"])
    return FitResult(
        model_name=layout.name, file=path, arch=layout.arch, n_layer=layout.n_layer,
        is_moe=layout.is_moe, llama_bin=fit_cmd[0], gpus=gpus,
        skipped_builds=[str(p) for p, _ in checked[:-1]], llama_cpp_command=cmd,
        llama_cpp_fit=line, context_length=lm["context_length"],
        gpu_offload_layers=lm["gpu_offload_layers"], moe_layers_on_cpu=lm["moe_layers_on_cpu"],
        expert_layers_on_cpu=lm["expert_layers_on_cpu"], notes=notes, fit_log=fit_log, lms_command=lms)
