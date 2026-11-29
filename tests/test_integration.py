import os
import stat
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

from lmfit import FitOptions, run_fit_for_model
from lmfit import config, lms
from lmfit.core import target_with_mmproj
from lmfit.errors import LmfitError
from lmfit.llama import Cancelled, find_fit_command

from .test_lmfit import make_gguf

FAKE = """#!{py}
import sys, time
a = sys.argv[1:]
if "--list-devices" in a:
    print("Available devices:")
    print("  CUDA0: Fake GPU (24000 MiB, 20000 MiB free)")
    sys.exit(0)
sys.stderr.write("llama_params_fit: working\\n"); sys.stderr.flush()
if "--sleep" in a:
    time.sleep(30)
open({argfile!r}, "w").write(" ".join(a))
print("-c 16384 -ngl 99 -ot \\"blk\\\\.4\\\\.ffn_down_exps=CPU,blk\\\\.5\\\\.ffn_down_exps=CPU\\"")
"""


@unittest.skipIf(sys.platform == "win32", "fake binary is a POSIX script")
class FakeLlama(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.argfile = str(self.d / "args.txt")
        self.bin = self.d / "llama-fit-params"
        self.bin.write_text(FAKE.format(py=sys.executable, argfile=self.argfile))
        self.bin.chmod(self.bin.stat().st_mode | stat.S_IXUSR)
        self.model = self.d / "m.gguf"
        make_gguf(self.model, "demo", 6, [2, 3, 4, 5])

    def opts(self, **kw):
        return FitOptions(model=str(self.model), llama_bin=str(self.bin), **kw)

    def test_find(self):
        cmd, gpus, _ = find_fit_command(str(self.bin))
        self.assertEqual(cmd, [str(self.bin.resolve())])
        self.assertTrue(gpus[0].startswith("CUDA0"))

    def test_full_run_and_live_log(self):
        logs = []
        r = run_fit_for_model(self.opts(flash_attn="on"), on_log=logs.append)
        self.assertEqual((r.context_length, r.gpu_offload_layers, r.moe_layers_on_cpu), (16384, 6, 4))
        self.assertIn("llama_params_fit: working", logs)
        self.assertIn("-fa on", Path(self.argfile).read_text())

    def test_mmproj_added_to_target(self):
        (self.d / "mmproj-x.gguf").write_bytes(b"\0" * (300 * 1024 * 1024))
        r = run_fit_for_model(self.opts())
        self.assertIn("--fit-target 1324", Path(self.argfile).read_text())
        self.assertTrue(any("projector" in n for n in r.notes))
        run_fit_for_model(self.opts(include_mmproj=False))
        self.assertNotIn("--fit-target", Path(self.argfile).read_text())

    def test_cancel(self):
        ev = threading.Event()
        threading.Timer(0.5, ev.set).start()
        t = time.time()
        with self.assertRaises(Cancelled):
            run_fit_for_model(self.opts(extra=["--sleep"]), cancel=ev)
        self.assertLess(time.time() - t, 10)

    def test_no_binary(self):
        with self.assertRaises(LmfitError):
            run_fit_for_model(FitOptions(model=str(self.model), llama_bin=str(self.d / "missing")))


class Misc(unittest.TestCase):
    def test_target_with_mmproj(self):
        mb = 1024 * 1024
        self.assertEqual(target_with_mmproj(None, 300 * mb, 2), "1324,1024")
        self.assertEqual(target_with_mmproj("2048", 1, 1), "2049")
        self.assertEqual(target_with_mmproj("512,256", 100 * mb), "612,256")
        with self.assertRaises(ValueError):
            target_with_mmproj("abc", mb)

    def test_parse_ps(self):
        self.assertEqual(lms.parse_ps(""), [])
        self.assertEqual(lms.parse_ps("[]"), [])
        self.assertEqual(lms.parse_ps('[{"identifier": "qwen"}]'), ["qwen"])
        self.assertIsNone(lms.parse_ps("not json"))

    def test_config_roundtrip(self):
        p = Path(tempfile.mkdtemp()) / "sub" / "c.json"
        o = FitOptions(model="x", ctx=4096, extra=["-np", "4"], include_mmproj=False)
        self.assertTrue(config.save({"last": config.options_to_dict(o)}, p))
        self.assertEqual(config.options_from_dict(config.load(p)["last"]), o)
        self.assertEqual(config.load(p.parent / "none.json"), {})
        self.assertEqual(config.options_from_dict({"bogus": 1, "ctx": 8}).ctx, 8)


class GuiSmoke(unittest.TestCase):
    def test_construct(self):
        try:
            import tkinter as tk
            root = tk.Tk()
        except Exception as e:
            self.skipTest(f"no Tk/display: {e}")
        os.environ["LMFIT_CONFIG"] = str(Path(tempfile.mkdtemp()) / "c.json")
        from lmfit.gui import App
        app = App(root)
        root.update()
        app._collect_options()
        root.destroy()


if __name__ == "__main__":
    unittest.main()
