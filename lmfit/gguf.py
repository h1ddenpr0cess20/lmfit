"""Minimal GGUF header parser, used only to learn the model's layer layout."""

import os
import re
import struct
from pathlib import Path

_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f",
           7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


class _Reader:
    def __init__(self, f):
        self.f = f

    def read(self, fmt):
        size = struct.calcsize(fmt)
        data = self.f.read(size)
        if len(data) != size:
            raise ValueError("unexpected end of GGUF header")
        return struct.unpack(fmt, data)[0]

    def string(self):
        n = self.read("<Q")
        return self.f.read(n).decode("utf-8", errors="replace")

    def value(self, vtype, skip_big_arrays=True):
        if vtype in _SCALAR:
            return self.read(_SCALAR[vtype])
        if vtype == 8:
            return self.string()
        if vtype == 9:
            itype = self.read("<I")
            n = self.read("<Q")
            # Tokenizer arrays are huge; we only need their length.
            if skip_big_arrays and n > 4096:
                if itype in _SCALAR:
                    self.f.seek(n * struct.calcsize(_SCALAR[itype]), 1)
                else:
                    for _ in range(n):
                        self.value(itype, skip_big_arrays)
                return _ArrayLen(n)
            return [self.value(itype, skip_big_arrays) for _ in range(n)]
        raise ValueError(f"unknown GGUF value type {vtype}")


class _ArrayLen:
    """Stand-in for a large array whose contents we skipped."""

    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n


def read_gguf(path):
    """Return (metadata dict, {tensor_name: size_in_bytes})."""
    with open(path, "rb") as f:
        r = _Reader(f)
        if f.read(4) != b"GGUF":
            raise ValueError(f"{path} is not a GGUF file")
        version = r.read("<I")
        if version < 2:
            raise ValueError("GGUF v1 is not supported")
        n_tensors = r.read("<Q")
        n_kv = r.read("<Q")
        meta = {}
        for _ in range(n_kv):
            key = r.string()
            meta[key] = r.value(r.read("<I"))
        infos = []
        for _ in range(n_tensors):
            name = r.string()
            n_dims = r.read("<I")
            for _ in range(n_dims):
                r.read("<Q")
            r.read("<I")  # ggml type
            offset = r.read("<Q")
            infos.append((offset, name))
        align = int(meta.get("general.alignment", 32))
        pos = f.tell()
        data_start = (pos + align - 1) // align * align
        file_size = os.path.getsize(path)

    # Sizes come from the gaps between offsets, so no quant-type table is
    # needed and new quant formats just work.
    infos.sort()
    sizes = {}
    for i, (off, name) in enumerate(infos):
        end = infos[i + 1][0] if i + 1 < len(infos) else file_size - data_start
        sizes[name] = end - off
    return meta, sizes


def gguf_parts(path):
    """All shards of a split GGUF (model-00001-of-00003.gguf ...)."""
    path = Path(path)
    m = re.match(r"(.*)-(\d{5})-of-(\d{5})\.gguf$", path.name)
    if not m:
        return [path]
    prefix, _, total = m.groups()
    parts = [path.with_name(f"{prefix}-{i:05d}-of-{total}.gguf")
             for i in range(1, int(total) + 1)]
    missing = [p.name for p in parts if not p.exists()]
    if missing:
        raise FileNotFoundError(f"missing GGUF shards: {', '.join(missing)}")
    return parts


EXPERT_RE = re.compile(r"\.ffn_(gate|up|down|gate_up)_(ch)?exps\b")


class Layout:
    """Which layers of the model have MoE expert tensors."""

    def __init__(self, path):
        meta, names = {}, set()
        for p in gguf_parts(path):
            m, sizes = read_gguf(p)
            meta = meta or m
            names.update(sizes)
        arch = meta.get("general.architecture", "llama")
        self.name = meta.get("general.name") or Path(path).stem
        self.arch = arch
        self.n_layer = int(meta.get(f"{arch}.block_count", 0))
        self.n_ctx_train = int(meta.get(f"{arch}.context_length", 0))
        self.has_experts = [False] * self.n_layer
        for n in names:
            m = re.match(r"blk\.(\d+)\.", n)
            if m and int(m.group(1)) < self.n_layer and EXPERT_RE.search(n):
                self.has_experts[int(m.group(1))] = True
        self.is_moe = any(self.has_experts)
