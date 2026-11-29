import struct
import tempfile
import unittest
from pathlib import Path

from lmfit.gguf import Layout, read_gguf
from lmfit.llama import parse_fit_args
from lmfit.core import build_lms_command
from lmfit.models import resolve_model
from lmfit.errors import LmfitError
from lmfit.translate import translate


def _s(x):
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def make_gguf(path, arch, n_layer, expert_layers, dense_extra=()):
    kvs = [("general.architecture", 8, _s(arch)), (f"{arch}.block_count", 4, struct.pack("<I", n_layer))]
    names = [f"blk.{i}.attn_q.weight" for i in range(n_layer)]
    names += [f"blk.{i}.ffn_down_exps.weight" for i in expert_layers]
    head = b"GGUF" + struct.pack("<IQQ", 3, len(names), len(kvs))
    for k, t, v in kvs:
        head += _s(k) + struct.pack("<I", t) + v
    for i, n in enumerate(names):
        head += _s(n) + struct.pack("<I", 1) + struct.pack("<Q", 4) + struct.pack("<I", 0) + struct.pack("<Q", i * 32)
    pad = (-len(head)) % 32
    Path(path).write_bytes(head + b"\0" * pad + b"\0" * (32 * len(names)))


class Tests(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())

    def test_layout_moe_skips_dense_layers(self):
        p = self.d / "m.gguf"
        make_gguf(p, "demo", 6, [2, 3, 4, 5])
        lay = Layout(p)
        self.assertEqual(lay.n_layer, 6)
        self.assertTrue(lay.is_moe)
        self.assertEqual(lay.has_experts, [False, False, True, True, True, True])
        meta, sizes = read_gguf(p)
        self.assertEqual(len(sizes), 10)

    def test_parse_fit_args(self):
        f = parse_fit_args(r'-c 32768 -ngl 20 -ts 3,1 -ot "blk\.30\.ffn_(up|down)_exps=CPU,blk\.31\.ffn_down_exps=CPU"')
        self.assertEqual((f["c"], f["ngl"], f["ts"]), (32768, 20, [3.0, 1.0]))
        self.assertEqual(len(f["ot"]), 2)

    def test_translate_counts_only_expert_layers(self):
        p = self.d / "m.gguf"
        make_gguf(p, "demo", 6, [2, 3, 4, 5])
        fit = {"c": 8192, "ngl": 99, "ts": None,
               "ot": [(r"blk\.4\.ffn_down_exps", "CPU"), (r"blk\.5\.ffn_down_exps", "CPU")]}
        lm, _ = translate(fit, Layout(p))
        self.assertEqual(lm["gpu_offload_layers"], 6)
        self.assertEqual(lm["expert_layers_on_cpu"], 2)
        # first expert layers are 2,3 -> slider must cover layers 0..3
        self.assertEqual(lm["moe_layers_on_cpu"], 4)

    def test_build_lms_command(self):
        self.assertIn("max", build_lms_command("m", 10, 10, 4096))
        self.assertIn("off", build_lms_command("m", 0, 10, 4096))
        self.assertIn("0.5000", build_lms_command("m", 5, 10, 4096))

    def test_resolve_model(self):
        sub = self.d / "org" / "model"
        sub.mkdir(parents=True)
        make_gguf(sub / "qwen3-q4.gguf", "demo", 2, [])
        (sub / "mmproj-x.gguf").write_bytes(b"")
        path, key = resolve_model("qwen3", str(self.d))
        self.assertEqual(key, "org/model/qwen3-q4.gguf")
        with self.assertRaises(LmfitError):
            resolve_model("nope", str(self.d))

    def test_no_duplicate_models(self):
        import json
        from unittest import mock
        from lmfit.models import list_models, lmstudio_model_dirs
        models = self.d / ".lmstudio" / "models"
        (models / "org").mkdir(parents=True)
        make_gguf(models / "org" / "a.gguf", "demo", 2, [])
        # settings.json points at the same folder as the default location
        (self.d / ".lmstudio" / "settings.json").write_text(json.dumps({"downloadsFolder": str(models)}))
        with mock.patch("pathlib.Path.home", return_value=self.d):
            self.assertEqual(len(lmstudio_model_dirs()), 1)
            self.assertEqual([k for k, _ in list_models()], ["org/a.gguf"])


if __name__ == "__main__":
    unittest.main()
