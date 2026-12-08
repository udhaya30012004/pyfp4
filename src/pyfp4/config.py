"""Configuration dataclasses, presets, and result schemas for ``pyfp4`` (zero torch imports)."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

QuantMethod = Literal["gptq", "aw_4o6", "rtn"]
InputScalePolicy = Literal["hybrid", "absmax", "token_p9999"]

DEFAULT_EXCLUDE_MODULES: tuple[str, ...] = ("lm_head", "model.embed_tokens", "embed_tokens")
DEFAULT_EXCLUDE_PREFIXES: tuple[str, ...] = (
    "visual.",
    "vision_tower.",
    "vision_model.",
    "mm_projector.",
    "multi_modal_projector.",
)

_SHARD_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(b|kb|mb|gb|tb)?\s*$", re.IGNORECASE)
_UNIT_MULT = {
    None: 1,
    "b": 1,
    "kb": 1_000,
    "mb": 1_000_000,
    "gb": 1_000_000_000,
    "tb": 1_000_000_000_000,
}


def parse_shard_size(size: int | str) -> int:
    """Parse a shard size like ``'4GB'``, ``'512MB'``, or integer bytes into positive bytes."""
    if isinstance(size, bool):
        raise ValueError(f"Invalid shard size: {size!r}")
    if isinstance(size, int):
        if size <= 0:
            raise ValueError(f"Shard size must be positive, got {size}")
        return size
    if isinstance(size, str):
        m = _SHARD_RE.match(size)
        if not m:
            raise ValueError(f"Cannot parse shard size {size!r}. Expected e.g. '4GB', '512MB', or int bytes.")
        val = float(m.group(1))
        unit = m.group(2).lower() if m.group(2) else None
        out = int(val * _UNIT_MULT[unit])
        if out <= 0:
            raise ValueError(f"Shard size must be positive, got {size!r}")
        return out
    raise TypeError(f"Expected int or str for max_shard_size, got {type(size).__name__}")


@dataclass
class NVFP4Config:
    """Configuration for pure-PyTorch NVFP4 quantization."""

    method: QuantMethod = "gptq"
    smooth: bool = True
    protect_outliers: bool = True
    outlier_pct: float = 0.14
    outlier_top_k: int | None = None
    min_outlier_ratio: float = 200.0
    input_scale_policy: InputScalePolicy = "hybrid"
    n_calib_samples: int = 128
    seq_len: int = 2048
    batch_size: int = 8
    damp_percent: float = 0.05
    seed: int = 42
    max_shard_size: int | str = "4GB"
    exclude_modules: tuple[str, ...] = DEFAULT_EXCLUDE_MODULES
    exclude_prefixes: tuple[str, ...] = DEFAULT_EXCLUDE_PREFIXES
    torch_dtype: str = "bfloat16"
    device: str = "auto"

    def __post_init__(self) -> None:
        if self.method not in ("gptq", "aw_4o6", "rtn"):
            raise ValueError(f"Unknown method {self.method!r}. Expected 'gptq', 'aw_4o6', or 'rtn'.")
        if self.input_scale_policy not in ("hybrid", "absmax", "token_p9999"):
            raise ValueError(
                f"Unknown input_scale_policy {self.input_scale_policy!r}. "
                "Expected 'hybrid', 'absmax', or 'token_p9999'."
            )
        if not (0.0 <= self.outlier_pct <= 1.0):
            raise ValueError(f"outlier_pct must be in [0.0, 1.0], got {self.outlier_pct}")
        if self.outlier_top_k is not None and self.outlier_top_k < 0:
            raise ValueError(f"outlier_top_k must be >= 0 or None, got {self.outlier_top_k}")
        if self.n_calib_samples <= 0:
            raise ValueError(f"n_calib_samples must be > 0, got {self.n_calib_samples}")
        if self.seq_len <= 0:
            raise ValueError(f"seq_len must be > 0, got {self.seq_len}")
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {self.batch_size}")
        if self.damp_percent < 0.0:
            raise ValueError(f"damp_percent must be >= 0.0, got {self.damp_percent}")
        if self.torch_dtype not in ("bfloat16", "float16", "float32"):
            raise ValueError(f"Unsupported torch_dtype {self.torch_dtype!r}. Expected bfloat16, float16, or float32.")
        # Validate shard size eagerly
        parse_shard_size(self.max_shard_size)
        self.exclude_modules = tuple(self.exclude_modules)
        self.exclude_prefixes = tuple(self.exclude_prefixes)

    @property
    def max_shard_bytes(self) -> int:
        return parse_shard_size(self.max_shard_size)

    @classmethod
    def from_preset(cls, preset: str) -> "NVFP4Config":
        """Build a named preset: ``'default'``, ``'high-accuracy'``, ``'fast'``, ``'pure-fp4'``, ``'rtn'``."""
        key = preset.strip().lower().replace("_", "-")
        if key == "default":
            return cls()
        if key == "high-accuracy":
            return cls.high_accuracy()
        if key == "fast":
            return cls.fast()
        if key == "pure-fp4":
            return cls.pure_fp4()
        if key == "rtn":
            return cls.rtn()
        raise ValueError(
            f"Unknown preset {preset!r}. Expected 'default', 'high-accuracy', 'fast', 'pure-fp4', or 'rtn'."
        )

    @classmethod
    def high_accuracy(cls) -> "NVFP4Config":
        """Benchmarked v2 champion: W4A4-gated SmoothQuant + FP64 GPTQ + 4/6 + Outlier BF16 (512 samples)."""
        return cls(method="gptq", smooth=True, protect_outliers=True, n_calib_samples=512, seq_len=2048)

    @classmethod
    def fast(cls) -> "NVFP4Config":
        """Fast non-GPTQ mode: Activation-Weighted Bidirectional 4/6 + Outlier BF16."""
        return cls(method="aw_4o6", smooth=False, protect_outliers=True, n_calib_samples=128, seq_len=2048)

    @classmethod
    def pure_fp4(cls) -> "NVFP4Config":
        """100% pure 4-bit (zero BF16 outlier layers): W4A4-gated SmoothQuant + FP64 GPTQ + 4/6."""
        return cls(method="gptq", smooth=True, protect_outliers=False, n_calib_samples=128, seq_len=2048)

    @classmethod
    def rtn(cls) -> "NVFP4Config":
        """Baseline Round-to-Nearest NVFP4 (ModelOpt RTN parity)."""
        return cls(
            method="rtn",
            smooth=False,
            protect_outliers=False,
            input_scale_policy="absmax",
            n_calib_samples=128,
            seq_len=2048,
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["exclude_modules"] = list(self.exclude_modules)
        d["exclude_prefixes"] = list(self.exclude_prefixes)
        return d


@dataclass
class QuantizationResult:
    """Structured summary returned by ``pyfp4.quantize(...)``."""

    output_dir: str
    method: str
    quantized_linears: int
    total_eligible_linears: int
    excluded_modules: list[str]
    dynamic_outliers: list[str]
    shard_files: list[str]
    safetensors_bytes: int
    mean_unweighted_mse: float
    mean_hessian_out_mse: float | None = None
    mean_non_six_blocks_pct: float = 0.0
    aw_4o6_fallbacks: int = 0
    elapsed_seconds: float = 0.0
    smoothquant_report: dict[str, Any] = field(default_factory=dict)
    integrity: dict[str, Any] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out

    def __str__(self) -> str:
        gb = self.safetensors_bytes / 1e9
        return (
            f"QuantizationResult(output_dir={self.output_dir!r}, method={self.method!r}, "
            f"quantized={self.quantized_linears}/{self.total_eligible_linears}, "
            f"size={gb:.3f} GB, shards={len(self.shard_files)}, "
            f"mse={self.mean_unweighted_mse:.4e}, elapsed={self.elapsed_seconds:.1f}s)"
        )
