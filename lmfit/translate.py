"""Mapping llama.cpp's fitted arguments onto LM Studio's load settings."""

import re


def translate(fit, layout):
    """Map llama.cpp's fitted args onto LM Studio's settings.

    llama.cpp moves experts of the *last* GPU layers to CPU and may split one
    boundary layer partway. LM Studio's MoE slider moves the experts of the
    *first* N layers, whole layers only. Same memory as long as the expert layers
    are the same size, which they are in standard MoE models. A partly split
    boundary layer is rounded to 'its experts on CPU'.
    """
    L = layout.n_layer
    notes = []
    ngl = fit["ngl"]
    if ngl is None or ngl < 0 or ngl > L:  # -1 = all layers (llama.cpp default)
        ngl = L
    gpu_layers = ngl
    cpu_moe_layers = set()
    partial_dense = 0
    gpu_overflow = 0
    for pat, buft in fit["ot"]:
        if buft.upper() != "CPU":
            gpu_overflow += 1  # spills to another GPU: LM Studio's split handles that
            continue
        m = re.search(r"blk\\?\.(\d+)\\?\.", pat)
        if m is None:  # "blk\.\d+\..." = every layer's experts
            cpu_moe_layers.update(i for i in range(L) if layout.has_experts[i])
            continue
        il = int(m.group(1))
        if il < L and layout.has_experts[il]:
            cpu_moe_layers.add(il)
            if "exps" not in pat:
                notes.append(f"llama.cpp split layer {il} partway; rounded to that layer's experts on CPU.")
        else:
            partial_dense += 1

    if partial_dense:
        gpu_layers = max(0, gpu_layers - partial_dense)
        notes.append(f"llama.cpp put part of {partial_dense} layer(s) on CPU; LM Studio can't split a layer, "
                     f"so GPU Offload is reduced by {partial_dense}.")

    # LM Studio slider: experts of layers 0..N-1 go to CPU. Pick N so that the
    # same number of expert layers move (layers without experts, like the dense
    # leading layers of DeepSeek/GLM, don't count).
    k = len(cpu_moe_layers)
    slider = 0
    if k:
        seen = 0
        for il in range(L):
            slider = il + 1
            if layout.has_experts[il]:
                seen += 1
                if seen >= k:
                    break

    if fit["ts"] and len(fit["ts"]) > 1:
        notes.append("llama.cpp split layers across GPUs as " + ",".join(str(int(x)) for x in fit["ts"]) +
                     ". LM Studio uses its own GPU split strategy, so per-GPU use may differ.")
    if gpu_overflow:
        notes.append(f"{gpu_overflow} override(s) moved tensors to another GPU rather than the CPU.")
    return {"context_length": fit["c"], "gpu_offload_layers": gpu_layers,
            "moe_layers_on_cpu": slider, "expert_layers_on_cpu": k}, notes
