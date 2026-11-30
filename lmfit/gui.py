"""Tkinter GUI (standard library only)."""

import queue
import shlex
import shutil
import subprocess
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from . import config, lms, theme
from .core import FitOptions, run_fit_for_model
from .errors import LmfitError
from .llama import Cancelled
from .report import settings_rows, settings_text, summary_line
from .models import list_models

CACHE_TYPES = ["", "f32", "f16", "bf16", "q8_0", "q5_1", "q5_0", "q4_1", "q4_0", "iq4_nl"]


def _opt_int(s, label):
    s = s.strip()
    if not s:
        return None
    try:
        return int(s)
    except ValueError:
        raise LmfitError(f"{label} must be a whole number.")


class App(ttk.Frame):
    def __init__(self, master, initial=None):
        super().__init__(master, padding=10)
        self.master.title("lmfit: llama.cpp --fit for LM Studio")
        self.grid(sticky="nsew")
        master.columnconfigure(0, weight=1)
        master.rowconfigure(0, weight=1)
        self.columnconfigure(1, weight=1)
        self.rowconfigure(4, weight=1)
        self.q = queue.Queue()
        self.cancel_event = threading.Event()
        self.cfg = config.load()
        self.dark = tk.BooleanVar(value=self.cfg.get("dark", theme.system_prefers_dark()))
        self.mmproj = tk.BooleanVar(value=True)
        self.preset = tk.StringVar()
        self.result = None
        self.models = []
        self.v = {k: tk.StringVar() for k in
                  ("model", "models_dir", "llama_bin", "fit_target", "fit_ctx", "ctx", "flash_attn",
                   "cache_k", "cache_v", "batch", "ubatch", "extra")}
        self._build()
        self.apply_theme()
        if initial and initial.model:
            self._load_initial(initial)
        elif self.cfg.get("last"):
            self._load_initial(config.options_from_dict(self.cfg["last"]))
        master.protocol("WM_DELETE_WINDOW", self._close)
        self.refresh_models()
        self.after(100, self._poll)

    # ---- layout ----
    def _build(self):
        r = 0
        ttk.Label(self, text="Model").grid(row=r, column=0, sticky="w")
        self.model_box = ttk.Combobox(self, textvariable=self.v["model"])
        self.model_box.grid(row=r, column=1, sticky="ew", padx=4, pady=2)
        bf = ttk.Frame(self)
        bf.grid(row=r, column=2, sticky="e")
        ttk.Button(bf, text="Browse…", command=self.browse_model).pack(side="left")
        ttk.Button(bf, text="Refresh", command=self.refresh_models).pack(side="left", padx=(4, 0))

        r += 1
        ttk.Label(self, text="Unload all models in LM Studio first: the fit measures memory that is free right now.",
                  style="Muted.TLabel").grid(row=r, column=0, columnspan=3, sticky="w", pady=(0, 6))

        r += 1
        pf = ttk.Frame(self)
        pf.grid(row=r, column=0, columnspan=3, sticky="ew", pady=(0, 6))
        ttk.Label(pf, text="Preset").pack(side="left")
        self.preset_box = ttk.Combobox(pf, textvariable=self.preset, width=24)
        self.preset_box.pack(side="left", padx=4)
        self.preset_box.bind("<<ComboboxSelected>>", lambda e: self.load_preset())
        ttk.Button(pf, text="Save", command=self.save_preset).pack(side="left")
        ttk.Button(pf, text="Delete", command=self.delete_preset).pack(side="left", padx=4)
        ttk.Checkbutton(pf, text="Dark mode", variable=self.dark, command=self._toggle_theme).pack(side="right")
        self._refresh_presets()

        r += 1
        opts = ttk.LabelFrame(self, text="Match your LM Studio settings (blank = llama.cpp default)", padding=8)
        opts.grid(row=r, column=0, columnspan=3, sticky="ew")
        for c in (1, 3):
            opts.columnconfigure(c, weight=1)
        fields = [
            ("Flash Attention", "flash_attn", ["", "on", "off", "auto"], "Flash Attention"),
            ("Fixed context (--ctx)", "ctx", None, "Context Length"),
            ("K cache type", "cache_k", CACHE_TYPES, "K Cache Quantization"),
            ("V cache type", "cache_v", CACHE_TYPES, "V Cache Quantization"),
            ("Batch size", "batch", None, "Evaluation Batch Size"),
            ("Micro-batch (ubatch)", "ubatch", None, ""),
            ("Fit target (MiB per GPU)", "fit_target", None, ""),
            ("Min context (--fit-ctx)", "fit_ctx", None, ""),
        ]
        for i, (label, key, choices, _) in enumerate(fields):
            row, col = divmod(i, 2)
            ttk.Label(opts, text=label).grid(row=row, column=col * 2, sticky="w", padx=(0, 4), pady=2)
            if choices is not None:
                w = ttk.Combobox(opts, textvariable=self.v[key], values=choices, state="readonly", width=12)
            else:
                w = ttk.Entry(opts, textvariable=self.v[key], width=14)
            w.grid(row=row, column=col * 2 + 1, sticky="ew", padx=(0, 12), pady=2)
        row = len(fields) // 2
        ttk.Label(opts, text="Extra llama.cpp args").grid(row=row, column=0, sticky="w")
        ttk.Entry(opts, textvariable=self.v["extra"]).grid(row=row, column=1, columnspan=3, sticky="ew", pady=2)
        row += 1
        ttk.Checkbutton(opts, text="Count vision projector (mmproj) in the fit", variable=self.mmproj).grid(
            row=row, column=0, columnspan=4, sticky="w")
        row += 1
        ttk.Label(opts, text="llama binary").grid(row=row, column=0, sticky="w")
        ttk.Entry(opts, textvariable=self.v["llama_bin"]).grid(row=row, column=1, columnspan=2, sticky="ew", pady=2)
        ttk.Button(opts, text="Browse…", command=self.browse_llama).grid(row=row, column=3, sticky="w", padx=4)
        row += 1
        ttk.Label(opts, text="Models folder").grid(row=row, column=0, sticky="w")
        ttk.Entry(opts, textvariable=self.v["models_dir"]).grid(row=row, column=1, columnspan=2, sticky="ew", pady=2)
        ttk.Button(opts, text="Browse…", command=self.browse_models_dir).grid(row=row, column=3, sticky="w", padx=4)

        r += 1
        out = ttk.Frame(self)
        out.grid(row=r, column=0, columnspan=3, sticky="nsew", pady=8)
        out.columnconfigure(0, weight=1)
        self.rowconfigure(r, weight=1)
        self.run_btn = ttk.Button(out, text="Run fit", command=self.run)
        self.run_btn.grid(row=0, column=0, sticky="w")
        self.cancel_btn = ttk.Button(out, text="Cancel", command=self.cancel_run, state="disabled")
        self.cancel_btn.grid(row=0, column=0, sticky="w", padx=(80, 0))
        self.progress = ttk.Progressbar(out, mode="indeterminate", length=120)
        self.progress.grid(row=0, column=0, sticky="e")
        self.status = tk.StringVar(value="Ready.")
        ttk.Label(out, textvariable=self.status).grid(row=0, column=0)

        # result panel
        self.summary = tk.StringVar()
        ttk.Label(out, textvariable=self.summary, style="Muted.TLabel").grid(row=1, column=0, sticky="w", pady=(8, 0))
        self.gpu_line = tk.StringVar()
        ttk.Label(out, textvariable=self.gpu_line, style="Muted.TLabel", wraplength=700).grid(row=2, column=0, sticky="w")
        self.cards = ttk.LabelFrame(out, text="Enter these in LM Studio's load dialog", padding=8)
        self.cards.columnconfigure(1, weight=1)
        self.cards.grid(row=3, column=0, sticky="ew", pady=6)
        self.cards.grid_remove()
        self.notes_frame = ttk.Frame(out)
        self.notes_frame.grid(row=4, column=0, sticky="ew")

        # llama.cpp log: shown while running, tucked away afterwards
        self.log_open = tk.BooleanVar(value=False)
        self.log_toggle = ttk.Checkbutton(out, text="Show llama.cpp log", variable=self.log_open,
                                          command=self._sync_log)
        self.log_toggle.grid(row=5, column=0, sticky="w")
        self.log_frame = ttk.Frame(out)
        self.log_frame.columnconfigure(0, weight=1)
        self.log_frame.rowconfigure(0, weight=1)
        self.text = tk.Text(self.log_frame, height=10, wrap="word", state="disabled")
        self.text.grid(row=0, column=0, sticky="nsew")
        sb = ttk.Scrollbar(self.log_frame, command=self.text.yview)
        sb.grid(row=0, column=1, sticky="ns")
        self.text["yscrollcommand"] = sb.set
        out.rowconfigure(1, weight=0)
        out.rowconfigure(6, weight=1)

        ab = ttk.Frame(out)
        ab.grid(row=7, column=0, sticky="e", pady=(6, 0))
        self.copy_set_btn = ttk.Button(ab, text="Copy settings", command=self.copy_settings, state="disabled")
        self.copy_set_btn.pack(side="left")
        self.copy_btn = ttk.Button(ab, text="Copy lms command", command=self.copy_cmd, state="disabled")
        self.copy_btn.pack(side="left", padx=4)
        self.apply_btn = ttk.Button(ab, text="Apply (lms load)", command=self.apply, state="disabled")
        self.apply_btn.pack(side="left")

    # ---- model picking ----
    def _load_initial(self, o):
        m = {"model": o.model or "", "models_dir": o.models_dir or "", "llama_bin": o.llama_bin or "",
             "fit_target": o.fit_target or "", "fit_ctx": o.fit_ctx or "", "ctx": o.ctx or "",
             "flash_attn": o.flash_attn or "", "cache_k": o.cache_type_k or "", "cache_v": o.cache_type_v or "",
             "batch": o.batch or "", "ubatch": o.ubatch or "", "extra": " ".join(shlex.quote(x) for x in o.extra)}
        for k, val in m.items():
            self.v[k].set(str(val))
        self.mmproj.set(o.include_mmproj)

    # ---- presets / saved settings ----
    def _refresh_presets(self):
        self.preset_box["values"] = sorted(self.cfg.get("presets", {}))

    def save_preset(self):
        name = self.preset.get().strip()
        if not name:
            messagebox.showinfo("lmfit", "Type a preset name first.")
            return
        try:
            o = self._collect_options()
        except LmfitError as e:
            messagebox.showerror("lmfit", str(e))
            return
        self.cfg.setdefault("presets", {})[name] = config.options_to_dict(o)
        config.save(self.cfg)
        self._refresh_presets()
        self.status.set(f"Saved preset '{name}'.")

    def load_preset(self):
        d = self.cfg.get("presets", {}).get(self.preset.get())
        if d:
            self._load_initial(config.options_from_dict(d))

    def delete_preset(self):
        if self.cfg.get("presets", {}).pop(self.preset.get(), None) is not None:
            config.save(self.cfg)
            self._refresh_presets()
            self.preset.set("")

    def _close(self):
        try:
            self.cfg["last"] = config.options_to_dict(self._collect_options())
            config.save(self.cfg)
        except LmfitError:
            pass
        self.cancel_event.set()
        self.master.destroy()

    def refresh_models(self):
        self.models = list_models(self.v["models_dir"].get().strip() or None)
        self.model_box["values"] = [k for k, _ in self.models]

    def browse_model(self):
        p = filedialog.askopenfilename(title="Choose a GGUF", filetypes=[("GGUF", "*.gguf"), ("All", "*")])
        if p:
            self.v["model"].set(p)

    def browse_llama(self):
        p = filedialog.askopenfilename(title="Choose the llama binary")
        if p:
            self.v["llama_bin"].set(p)

    def browse_models_dir(self):
        p = filedialog.askdirectory(title="LM Studio models folder")
        if p:
            self.v["models_dir"].set(p)
            self.refresh_models()

    # ---- running ----
    def _collect_options(self):
        g = lambda k: self.v[k].get().strip() or None
        try:
            extra = shlex.split(self.v["extra"].get())
        except ValueError as e:
            raise LmfitError(f"Extra args: {e}")
        return FitOptions(
            model=g("model") or "", llama_bin=g("llama_bin"), models_dir=g("models_dir"),
            fit_target=g("fit_target"), fit_ctx=_opt_int(self.v["fit_ctx"].get(), "Min context"),
            ctx=_opt_int(self.v["ctx"].get(), "Fixed context"), flash_attn=g("flash_attn"),
            cache_type_k=g("cache_k"), cache_type_v=g("cache_v"),
            batch=_opt_int(self.v["batch"].get(), "Batch size"),
            ubatch=_opt_int(self.v["ubatch"].get(), "Micro-batch"), extra=extra,
            include_mmproj=self.mmproj.get())

    def run(self):
        try:
            o = self._collect_options()
        except LmfitError as e:
            messagebox.showerror("lmfit", str(e))
            return
        loaded = lms.loaded_models()
        if loaded:
            ans = messagebox.askyesnocancel(
                "lmfit", "LM Studio has models loaded:\n  " + "\n  ".join(loaded) +
                "\n\nThey use GPU memory, so the fit would come out too small.\n\n"
                "Yes: unload them and run.   No: run anyway.   Cancel: stop.")
            if ans is None:
                return
            if ans:
                ok, out = lms.unload_all()
                if not ok:
                    messagebox.showerror("lmfit", f"Couldn't unload models:\n{out}")
                    return
        self.opts = o
        self.cancel_event = cancel = threading.Event()
        self.run_btn.state(["disabled"])
        self.cancel_btn.state(["!disabled"])
        self.apply_btn.state(["disabled"])
        self.copy_btn.state(["disabled"])
        self.copy_set_btn.state(["disabled"])
        self.progress.start(12)
        self.status.set("Running…")
        self._clear_result()
        self._show("")
        self.log_open.set(True)
        self._sync_log()

        def work():
            try:
                self.q.put(("ok", run_fit_for_model(o, on_log=lambda l: self.q.put(("log", l)), cancel=cancel)))
            except Cancelled:
                self.q.put(("cancelled", None))
            except LmfitError as e:
                self.q.put(("err", str(e)))
            except Exception as e:  # keep the GUI alive on unexpected failures
                self.q.put(("err", f"Unexpected error: {e!r}"))
        threading.Thread(target=work, daemon=True).start()

    def cancel_run(self):
        self.cancel_event.set()
        self.status.set("Cancelling…")

    def _append(self, line):
        self.text.configure(state="normal")
        self.text.insert("end", line + "\n")
        self.text.see("end")
        self.text.configure(state="disabled")

    def _poll(self):
        try:
            while True:
                kind, payload = self.q.get_nowait()
                if kind == "log":
                    self._append(payload)
                    continue
                self.progress.stop()
                self.progress["value"] = 0
                self.run_btn.state(["!disabled"])
                self.cancel_btn.state(["disabled"])
                if kind == "cancelled":
                    self.status.set("Cancelled.")
                elif kind == "err":
                    self.status.set("Failed.")
                    self._show(payload)
                    self.log_open.set(True)
                    self._sync_log()
                elif kind == "ok_text":
                    self.status.set("Loaded.")
                    messagebox.showinfo("lmfit", payload)
                else:
                    self._done(payload)
        except queue.Empty:
            pass
        self.after(100, self._poll)

    def apply_theme(self):
        p = theme.apply(self.master, self.dark.get())
        self.text.configure(background=p["field"], foreground=p["fg"], insertbackground=p["fg"],
                            selectbackground=p["select"], relief="flat", highlightthickness=1,
                            highlightbackground=p["border"], highlightcolor=p["border"])

    def _toggle_theme(self):
        self.apply_theme()
        self.cfg["dark"] = self.dark.get()
        config.save(self.cfg)

    def _sync_log(self):
        if self.log_open.get():
            self.log_frame.grid(row=6, column=0, sticky="nsew")
        else:
            self.log_frame.grid_remove()

    def _clear_result(self):
        self.summary.set("")
        self.gpu_line.set("")
        self.cards.grid_remove()
        for w in self.notes_frame.winfo_children():
            w.destroy()

    def _done(self, r):
        self.result = r
        self.status.set("Done.")
        self.summary.set(summary_line(r))
        self.gpu_line.set(f"Fitted on {'; '.join(r.gpus)}")
        for w in self.cards.winfo_children():
            w.destroy()
        for i, row in enumerate(settings_rows(r, self.opts)):
            dim = {} if row.matched else {"style": "Dim.TLabel"}
            ttk.Label(self.cards, text=row.label, **dim).grid(row=i, column=0, sticky="w", pady=2)
            ttk.Label(self.cards, text=row.value, style="Value.TLabel" if row.matched else "ValueDim.TLabel").grid(
                row=i, column=1, sticky="e", padx=(16, 8))
            ttk.Label(self.cards, text=row.hint, style="Dim.TLabel").grid(row=i, column=2, sticky="w")
        self.cards.grid()
        for n in r.notes:
            ttk.Label(self.notes_frame, text="• " + n, wraplength=700, style="Note.TLabel",
                      justify="left").pack(anchor="w")
        if r.moe_layers_on_cpu:
            ttk.Label(self.notes_frame, text="• lms load can't set the MoE slider; set it in LM Studio's load dialog.",
                      wraplength=700, style="Note.TLabel").pack(anchor="w")
        self.log_open.set(False)  # the raw log is only needed when something looks wrong
        self._sync_log()
        self.copy_btn.state(["!disabled"])
        self.copy_set_btn.state(["!disabled"])
        self.apply_btn.state(["!disabled"])

    def copy_settings(self):
        if self.result:
            self.clipboard_clear()
            self.clipboard_append(settings_text(self.result, self.opts))
            self.status.set("Copied settings.")

    def _show(self, s):
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.insert("1.0", s)
        self.text.configure(state="disabled")

    def copy_cmd(self):
        if self.result:
            self.clipboard_clear()
            self.clipboard_append(" ".join(shlex.quote(c) for c in self.result.lms_command))
            self.status.set("Copied.")

    def apply(self):
        r = self.result
        if not r:
            return
        if not shutil.which("lms"):
            messagebox.showerror("lmfit", "'lms' not found. Open LM Studio once, or run: npx lmstudio install-cli")
            return
        msg = "Load the model in LM Studio with these settings?"
        if r.moe_layers_on_cpu:
            msg += "\n\nlms load can't set the MoE slider; set it in LM Studio's load dialog."
        if not messagebox.askyesno("lmfit", msg):
            return
        self.status.set("Loading…")

        threading.Thread(target=self._apply_worker, args=(r,), daemon=True).start()

    def _apply_worker(self, r):
        p = subprocess.run(r.lms_command, capture_output=True, text=True)
        out = (p.stdout + p.stderr).strip()
        self.q.put(("err" if p.returncode else "ok_text",
                    out or f"lms exited with code {p.returncode}"))


def main(initial=None):
    try:
        root = tk.Tk()
    except tk.TclError as e:
        raise SystemExit(f"Can't open a window ({e}). Use the command line instead: lmfit <model>")
    root.geometry("780x820")
    App(root, initial)
    root.mainloop()
    return 0
