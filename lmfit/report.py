"""Presentation of a FitResult: the LM Studio settings to enter, shared by the CLI and GUI."""

from collections import namedtuple

# value: what to enter in LM Studio. hint: short extra context. matched: False when the value is
# just llama.cpp's default (the user didn't pass it), so it should be shown as secondary.
Row = namedtuple("Row", "label value hint matched")


def settings_rows(r, o):
    """Every LM Studio load setting that matters, in the order LM Studio shows them."""
    rows = [
        Row("Context Length", str(r.context_length), "fixed by you" if o.ctx else "fitted to your free memory", True),
        Row("GPU Offload", f"{r.gpu_offload_layers} / {r.n_layer}",
            "all layers" if r.gpu_offload_layers >= r.n_layer else "layers on GPU", True),
    ]
    if r.is_moe:
        rows.append(Row("Force MoE weights onto CPU", str(r.moe_layers_on_cpu),
                        "layers (slider counts from the first layer)" if r.moe_layers_on_cpu else "none needed", True))
    rows += [
        Row("Flash Attention", o.flash_attn or "llama.cpp default", "", bool(o.flash_attn)),
        Row("K Cache Quantization", o.cache_type_k or "f16", "" if o.cache_type_k else "llama.cpp default",
            bool(o.cache_type_k)),
        Row("V Cache Quantization", o.cache_type_v or "f16", "" if o.cache_type_v else "llama.cpp default",
            bool(o.cache_type_v)),
        Row("Evaluation Batch Size", str(o.batch) if o.batch else "llama.cpp default", "", bool(o.batch)),
    ]
    return rows


def summary_line(r):
    return f"{r.model_name}  ·  {r.arch}  ·  {r.n_layer} layers  ·  {'MoE' if r.is_moe else 'dense'}"


def settings_text(r, o):
    """Plain text of the settings, for copying."""
    w = max(len(x.label) for x in settings_rows(r, o))
    return "\n".join(f"{x.label.ljust(w)}  {x.value}" + (f"  ({x.hint})" if x.hint else "")
                     for x in settings_rows(r, o))
