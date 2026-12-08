"""``pyfp4`` — Pure-PyTorch Blackwell NVFP4 quantization for SGLang, vLLM, and TensorRT-LLM.

Uses PEP 562 lazy imports so ``import pyfp4`` and ``NVFP4Config`` stay instant and work
even before PyTorch is loaded.
"""

from __future__ import annotations

from typing import Any

from ._version import __version__
from .config import NVFP4Config, QuantizationResult, parse_shard_size

__all__ = [
    "__version__",
    "NVFP4Config",
    "QuantizationResult",
    "parse_shard_size",
    "quantize",
    "verify_checkpoint",
]


def __getattr__(name: str) -> Any:
    if name in ("quantize", "verify_checkpoint"):
        from . import api

        return getattr(api, name)
    raise AttributeError(f"module 'pyfp4' has no attribute {name!r}")
