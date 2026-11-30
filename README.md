# lmfit: llama.cpp `--fit on`, for LM Studio

lmfit doesn't estimate anything itself. It runs **`llama fit-params`**, the tool llama.cpp ships with the exact code behind `llama serve --fit on`. That tool measures your GPUs' free memory and sizes the model with llama.cpp's own allocator. lmfit then turns the result into LM Studio settings:

| llama.cpp `--fit` output | LM Studio setting |
|---|---|
| `-c N` | Context Length |
| `-ngl N` | GPU Offload |
| `-ot "blk\.K\.ffn_..._exps=CPU,..."` | Number of layers for which to force MoE weights onto CPU |

It comes as a command-line tool and a small desktop GUI. Both use the same code.

## Requirements

- Python 3.8+ (standard library only; the GUI needs Tkinter, included with most Python installs. On Debian/Ubuntu: `sudo apt install python3-tk`)
- llama.cpp: the same `llama` command you use for `llama serve --fit on`. lmfit finds it on PATH and runs `llama fit-params`, a hidden subcommand you can see with `llama help all`. Older builds with a separate `llama-fit-params` binary also work. If auto-detect misses it, pass `--llama-bin <path to llama>` (or fill in "llama binary" in the GUI).

## Install

```
pip install .
```

Or run without installing, from the repo folder: `python -m lmfit ...`

## GUI

```
lmfit --gui
```

Pick a model from your LM Studio library (or browse to a `.gguf`), set any options you changed in LM Studio, and press **Run fit**. The result shows the three load settings, the llama.cpp log, and any notes. llama.cpp's log streams in live, and **Cancel** stops a running fit. If LM Studio has models loaded, you're offered to unload them first. There is a **Dark mode** toggle (it follows your OS setting the first time). Settings are remembered between runs, and you can save named **presets** (stored in `~/.config/lmfit/config.json`, or the platform equivalent). **Copy lms command** and **Apply (lms load)** are available once a fit finishes.

## Command line

**First unload all models in LM Studio.** The fit measures memory that is free right now, the same as `--fit on` does.

```
lmfit qwen3-30b-a3b
```

The model argument can be a `.gguf` path, a folder, or part of a name in your LM Studio models folder.

By default it passes nothing extra, so the result is exactly a plain `llama serve --fit on`. If you change these in LM Studio, pass the same values so the fit matches:

| option | match this LM Studio setting |
|---|---|
| `--flash-attn on/off/auto` | Flash Attention |
| `--cache-type-k q8_0 --cache-type-v q8_0` | K / V Cache Quantization |
| `--batch 512` | Evaluation Batch Size |
| `--ctx 32768` | a fixed Context Length (fit then only adjusts the offload) |

`--fit-target` (MiB to keep free per GPU, default 1024) and `--fit-ctx` (minimum context, default 4096) work exactly as in llama.cpp. Anything after `--` goes straight to `llama fit-params`. `--json` prints machine-readable output.

`--unload` unloads all models in LM Studio first (without it, lmfit warns if any are loaded). If the model has a vision projector (`mmproj*.gguf`), its size is added to the first GPU's fit target automatically; `--no-mmproj` turns that off.

`--apply` runs `lms load` with the context length and GPU offload. `lms` has no flag for the MoE slider, so set that one in the load dialog.

## Use as a library

```python
from lmfit import FitOptions, run_fit_for_model

r = run_fit_for_model(FitOptions(model="qwen3-30b-a3b", flash_attn="on"))
print(r.context_length, r.gpu_offload_layers, r.moe_layers_on_cpu)
```

## Layout

| module | role |
|---|---|
| `lmfit/gguf.py` | GGUF header parser and per-layer expert detection |
| `lmfit/models.py` | finding models in LM Studio's folder |
| `lmfit/llama.py` | locating and running `llama fit-params` |
| `lmfit/translate.py` | llama.cpp args to LM Studio settings |
| `lmfit/lms.py` | `lms ps` / `lms unload` helpers |
| `lmfit/config.py` | saved settings and presets |
| `lmfit/core.py` | `FitOptions`, `FitResult`, `run_fit_for_model` |
| `lmfit/cli.py`, `lmfit/gui.py` | the two front ends |

Run the tests with `python -m unittest discover -s tests -t .` (they use a fake `llama` binary; the GUI smoke test is skipped without Tkinter or a display).

## Where LM Studio can't match llama.cpp exactly

These are the only places the result can differ from `--fit on`. The tool prints a note when one applies.

- **MoE slider direction.** llama.cpp moves the experts of the *last* layers to the CPU. LM Studio's slider moves the *first* N. The memory is the same because expert layers are the same size. lmfit skips layers with no experts (like the leading dense layers in DeepSeek/GLM) when it counts N.
- **Split layers.** llama.cpp can split one boundary layer partway. LM Studio only moves whole layers, so lmfit rounds that layer toward the CPU.
- **Multiple GPUs.** llama.cpp sets an exact per-GPU split (`-ts`). LM Studio uses its own split strategy.
- **Vision models.** llama.cpp's fit doesn't count the `mmproj` file, so lmfit adds its size to the first GPU's fit target (disable with `--no-mmproj`). If LM Studio keeps the projector off the GPU, this is slightly conservative.
- **Version.** LM Studio bundles its own llama.cpp build, so sizes may differ slightly from your downloaded release.
