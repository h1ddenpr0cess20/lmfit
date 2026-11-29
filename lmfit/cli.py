"""Command-line interface."""

import argparse
import json
import shlex
import subprocess
import sys

from .core import FitOptions, run_fit_for_model
from . import lms
from .errors import LmfitError


def build_parser():
    ap = argparse.ArgumentParser(
        prog="lmfit",
        description="Run llama.cpp's --fit on a model and print matching LM Studio settings.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Anything after -- is passed straight to llama fit-params.\n\n"
               "examples:\n"
               "  lmfit qwen3-30b-a3b\n"
               "  lmfit gpt-oss-120b --cache-type-k q8_0 --cache-type-v q8_0\n"
               "  lmfit glm-4.5-air --ctx 65536 --apply\n"
               "  lmfit model.gguf -- -np 4\n"
               "  lmfit --gui")
    ap.add_argument("model", nargs="?", help="GGUF path, model folder, or part of a model name in LM Studio's models folder")
    ap.add_argument("--gui", action="store_true", help="open the graphical interface")
    ap.add_argument("--llama-bin", help="path to your `llama` command or its folder (only needed if auto-detect misses it)")
    ap.add_argument("--fit-target", metavar="MiB[,MiB...]", help="same as llama.cpp --fit-target")
    ap.add_argument("--fit-ctx", type=int, metavar="N", help="same as llama.cpp --fit-ctx")
    ap.add_argument("--ctx", type=int, metavar="N", help="same as llama.cpp -c (fixed context; fit only adjusts offload)")
    ap.add_argument("--flash-attn", choices=["on", "off", "auto"], help="same as llama.cpp -fa")
    ap.add_argument("--cache-type-k", help="same as llama.cpp -ctk")
    ap.add_argument("--cache-type-v", help="same as llama.cpp -ctv")
    ap.add_argument("--batch", type=int, help="same as llama.cpp -b")
    ap.add_argument("--ubatch", type=int, help="same as llama.cpp -ub")
    ap.add_argument("--models-dir", help="LM Studio models folder (default: auto)")
    ap.add_argument("--no-mmproj", action="store_true",
                    help="don't add a vision projector's size to the fit target")
    ap.add_argument("--unload", action="store_true",
                    help="unload all models in LM Studio first (the fit needs free GPU memory)")
    ap.add_argument("--apply", action="store_true", help="load the model in LM Studio with 'lms load'")
    ap.add_argument("--json", action="store_true", help="print the result as JSON")
    return ap


def options_from_args(a, extra):
    return FitOptions(model=a.model, llama_bin=a.llama_bin, fit_target=a.fit_target, fit_ctx=a.fit_ctx,
                      ctx=a.ctx, flash_attn=a.flash_attn, cache_type_k=a.cache_type_k,
                      cache_type_v=a.cache_type_v, batch=a.batch, ubatch=a.ubatch,
                      models_dir=a.models_dir, extra=extra, include_mmproj=not a.no_mmproj)


def format_report(r, o):
    out = []
    if r.fit_log:
        out += r.fit_log + [""]
    out.append(f"{r.model_name}  ({r.arch}, {r.n_layer} layers, {'MoE' if r.is_moe else 'dense'})")
    out.append(f"llama.cpp --fit result: {r.llama_cpp_fit}\n")
    out += ["LM Studio load settings", "-----------------------",
            f"  Context Length ............................ {r.context_length}",
            f"  GPU Offload ............................... {r.gpu_offload_layers} / {r.n_layer}"]
    if r.is_moe:
        out.append("  Number of layers for which to force\n"
                   f"    MoE weights onto CPU .................... {r.moe_layers_on_cpu}")
    if o.flash_attn:
        out.append(f"  Flash Attention ........................... {o.flash_attn}")
    if o.cache_type_k or o.cache_type_v:
        out.append(f"  K / V Cache Quantization .................. {o.cache_type_k or 'f16'} / {o.cache_type_v or 'f16'}")
    if o.batch:
        out.append(f"  Evaluation Batch Size ..................... {o.batch}")
    out.append("\n  Any setting you didn't pass uses llama.cpp's default, same as a plain --fit on.")
    out += [f"\n  Note: {n}" for n in r.notes]
    out.append("\n  CLI: " + " ".join(shlex.quote(c) for c in r.lms_command))
    if r.moe_layers_on_cpu:
        out.append("  (lms load has no flag for the MoE slider: set it in the load dialog.)")
    return "\n".join(out)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = build_parser()
    a = ap.parse_args(argv)

    if a.gui or not a.model:
        if not a.gui:
            ap.error("a model is required (or pass --gui)")
        try:
            from .gui import main as gui_main
        except ImportError:
            sys.exit("The GUI needs Tkinter, which this Python lacks. Install it (Debian/Ubuntu: "
                     "sudo apt install python3-tk; Fedora: sudo dnf install python3-tkinter) "
                     "or use the command line.")
        return gui_main(options_from_args(a, extra))

    o = options_from_args(a, extra)
    loaded = lms.loaded_models()
    if loaded:
        if a.unload:
            ok, out = lms.unload_all()
            print("Unloaded: " + ", ".join(loaded) if ok else f"Couldn't unload models: {out}", file=sys.stderr)
        else:
            print("WARNING: LM Studio has models loaded (" + ", ".join(loaded) + "). They use GPU memory, so the "
                  "fit will come out too small. Unload them first, or pass --unload.", file=sys.stderr)
    try:
        r = run_fit_for_model(o)
    except LmfitError as e:
        sys.exit(str(e))
    print(f"Using {r.llama_bin}", file=sys.stderr)
    print("GPU(s): " + "; ".join(r.gpus), file=sys.stderr)
    for p in r.skipped_builds:
        print(f"Skipped {p}: it sees no GPU", file=sys.stderr)
    print("Ran: " + " ".join(shlex.quote(c) for c in r.llama_cpp_command), file=sys.stderr)

    if a.json:
        print(json.dumps(r.to_dict(), indent=2))
    else:
        print(format_report(r, o))

    if a.apply:
        if not lms.have_lms():
            sys.exit("'lms' not found. Open LM Studio once, or run: npx lmstudio install-cli")
        if r.moe_layers_on_cpu:
            print("\nNOTE: set the MoE slider in LM Studio first; 'lms load' can't pass it.")
        print("\nRunning: " + " ".join(r.lms_command))
        sys.exit(subprocess.call(r.lms_command))
    return 0
