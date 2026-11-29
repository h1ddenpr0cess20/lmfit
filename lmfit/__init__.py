"""lmfit: run llama.cpp's real `--fit on` and turn the result into LM Studio settings."""

from .core import FitOptions, FitResult, run_fit_for_model
from .errors import LmfitError

__version__ = "0.2.0"
__all__ = ["FitOptions", "FitResult", "LmfitError", "run_fit_for_model", "__version__"]
