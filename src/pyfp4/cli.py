"""Command-line interface for ``pyfp4`` (zero top-level torch imports for instant startup)."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from typing import Sequence

from ._version import __version__
from .config import NVFP4Config, parse_shard_size


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pyfp4",
        description="Pure-PyTorch Blackwell NVFP4 quantization for SGLang, vLLM, and TensorRT-LLM.",
    )
    parser.add_argument("--version", action="version", version=f"pyfp4 {__version__}")

    subparsers = parser.add_subparsers(dest="command", required=True)

    # --- pyfp4 quantize ---
    p_q = subparsers.add_parser("quantize", help="Quantize a Hugging Face causal LLM to NVFP4.")
    p_q.add_argument("model", help="Hugging Face repo ID or local model directory path.")
    p_q.add_argument("-o", "--output", required=True, help="Output directory for the NVFP4 checkpoint.")
    p_q.add_argument(
        "--preset",
        default="default",
        choices=["default", "high-accuracy", "fast", "pure-fp4", "rtn"],
        help="Quantization preset (default: SmoothQuant + GPTQ + 4/6 + Outlier BF16).",
    )
    p_q.add_argument("--method", choices=["gptq", "aw_4o6", "rtn"], default=None, help="Override quantization method.")
    p_q.add_argument(
        "--calibration",
        default="fineweb_ultrachat",
        help="Calibration source: fineweb_ultrachat, fineweb, ultrachat, wikitext2, hf:<repo>, or path to .pt tensor.",
    )
    p_q.add_argument("--samples", type=int, default=None, help="Number of calibration sequences.")
    p_q.add_argument("--seq-len", type=int, default=None, help="Calibration sequence length.")
    p_q.add_argument("--batch-size", type=int, default=None, help="Calibration / GPTQ batch size.")
    p_q.add_argument("--no-smooth", action="store_true", help="Disable W4A4-gated SmoothQuant.")
    p_q.add_argument("--no-protect-outliers", action="store_true", help="Disable automatic BF16 outlier layer protection.")
    p_q.add_argument("--outlier-pct", type=float, default=None, help="Fraction of down_proj layers to protect (default: 0.14).")
    p_q.add_argument("--outlier-top-k", type=int, default=None, help="Explicit number of outlier layers to protect in BF16.")
    p_q.add_argument("--max-shard-size", default=None, help="Max safetensors shard size (e.g. '4GB').")
    p_q.add_argument("--device", default=None, help="Target device: auto, cuda, cuda:0, cpu.")
    p_q.add_argument("--trust-remote-code", action="store_true", help="Allow custom HF model/tokenizer code.")
    p_q.add_argument("--token", default=None, help="Hugging Face auth token for gated models.")
    p_q.add_argument("--save-report", default=None, help="Optional JSON path to save quantization summary report.")
    p_q.add_argument("-q", "--quiet", action="store_true", help="Reduce console output.")

    # --- pyfp4 verify ---
    p_v = subparsers.add_parser("verify", help="Verify an exported NVFP4 checkpoint on disk.")
    p_v.add_argument("checkpoint_dir", help="Path to exported NVFP4 checkpoint directory.")

    # --- pyfp4 info ---
    subparsers.add_parser("info", help="Show pyfp4, Python, PyTorch, and GPU Blackwell compatibility info.")

    return parser


def _cmd_info() -> int:
    info: dict[str, object] = {
        "pyfp4_version": __version__,
        "python_version": sys.version.split()[0],
    }
    try:
        import torch

        info["torch_version"] = str(torch.__version__)
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            cc = torch.cuda.get_device_capability(0)
            info["gpu_name"] = str(torch.cuda.get_device_name(0))
            info["compute_capability"] = f"sm_{cc[0]}{cc[1]}"
            info["native_blackwell_fp4"] = cc[0] >= 10
    except ImportError:
        info["torch_version"] = None
        info["note"] = "PyTorch is not installed in this environment. Install with `pip install torch`."

    print(json.dumps(info, indent=2))
    return 0


def _cmd_quantize(args: argparse.Namespace) -> int:
    try:
        from .api import quantize
    except ImportError as exc:
        print(f"Error: Missing runtime dependency ({exc}). Install PyTorch & Transformers first.", file=sys.stderr)
        return 1

    cfg = NVFP4Config.from_preset(args.preset)
    if args.max_shard_size is not None:
        parse_shard_size(args.max_shard_size)
        cfg = dataclasses.replace(cfg, max_shard_size=args.max_shard_size)

    result = quantize(
        args.model,
        args.output,
        config=cfg,
        calibration=args.calibration,
        method=args.method,
        n_calib_samples=args.samples,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        protect_outliers=False if args.no_protect_outliers else None,
        outlier_pct=args.outlier_pct,
        outlier_top_k=args.outlier_top_k,
        smooth=False if args.no_smooth else None,
        device=args.device,
        trust_remote_code=args.trust_remote_code,
        token=args.token,
        verbose=not args.quiet,
    )
    if args.save_report:
        result.save_json(args.save_report)
    if not args.quiet:
        print(json.dumps(result.to_dict(), indent=2))
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    try:
        from .api import verify_checkpoint
    except ImportError as exc:
        print(f"Error: Missing runtime dependency ({exc}). Install PyTorch & safetensors first.", file=sys.stderr)
        return 1

    try:
        report = verify_checkpoint(args.checkpoint_dir)
    except (AssertionError, FileNotFoundError, ValueError) as exc:
        print(f"Verification FAILED: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "info":
        return _cmd_info()
    if args.command == "quantize":
        return _cmd_quantize(args)
    if args.command == "verify":
        return _cmd_verify(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
