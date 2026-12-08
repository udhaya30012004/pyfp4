"""High-level public Python API for ``pyfp4``."""

from __future__ import annotations

import dataclasses
import gc
import json
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn

from . import calibrate as ch
from . import data as cal_data
from . import export as exp
from . import gptq as gptq_mod
from . import ops
from . import smooth as smooth_mod
from .config import NVFP4Config, QuantizationResult


def _resolve_device(device_spec: str) -> torch.device:
    if device_spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_spec)


def _resolve_dtype(dtype_name: str) -> torch.dtype:
    mapping = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    return mapping[dtype_name]


def _extract_base_config(model: nn.Module, base_dir: Path | None) -> dict[str, Any]:
    if base_dir is not None and (base_dir / "config.json").is_file():
        return json.loads((base_dir / "config.json").read_text(encoding="utf-8"))
    cfg_obj = getattr(model, "config", None)
    if cfg_obj is not None and hasattr(cfg_obj, "to_dict"):
        return dict(cfg_obj.to_dict())
    return {"tie_word_embeddings": False}


def quantize(
    model_or_path: str | Path | nn.Module,
    output_dir: str | Path,
    *,
    config: NVFP4Config | None = None,
    calibration: str | Path | Sequence[str] | torch.Tensor = "fineweb_ultrachat",
    tokenizer: Any | None = None,
    method: str | None = None,
    n_calib_samples: int | None = None,
    seq_len: int | None = None,
    batch_size: int | None = None,
    protect_outliers: bool | None = None,
    outlier_pct: float | None = None,
    outlier_top_k: int | None = None,
    smooth: bool | None = None,
    device: str | None = None,
    trust_remote_code: bool = False,
    token: str | None = None,
    verbose: bool = True,
) -> QuantizationResult:
    """Quantize a Hugging Face causal LLM (or ``nn.Module``) to Blackwell NVFP4 and export to ``output_dir``."""
    t_total = time.perf_counter()

    cfg = dataclasses.replace(config) if config is not None else NVFP4Config()
    overrides: dict[str, Any] = {}
    if method is not None:
        overrides["method"] = method
    if n_calib_samples is not None:
        overrides["n_calib_samples"] = n_calib_samples
    if seq_len is not None:
        overrides["seq_len"] = seq_len
    if batch_size is not None:
        overrides["batch_size"] = batch_size
    if protect_outliers is not None:
        overrides["protect_outliers"] = protect_outliers
    if outlier_pct is not None:
        overrides["outlier_pct"] = outlier_pct
    if outlier_top_k is not None:
        overrides["outlier_top_k"] = outlier_top_k
    if smooth is not None:
        overrides["smooth"] = smooth
    if device is not None:
        overrides["device"] = device
    if overrides:
        cfg = dataclasses.replace(cfg, **overrides)

    target_device = _resolve_device(cfg.device)
    target_dtype = _resolve_dtype(cfg.torch_dtype)
    out_path = Path(output_dir)

    base_dir: Path | None = None
    loaded_model = False

    # 1. Load model & tokenizer (if path/repo_id passed)
    if isinstance(model_or_path, nn.Module):
        model = model_or_path
        model.eval()
        target_device = next(model.parameters()).device
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_ref = str(model_or_path)
        maybe_dir = Path(model_ref)
        if maybe_dir.is_dir():
            base_dir = maybe_dir

        if verbose:
            print(f"[pyfp4] Loading model {model_ref!r} on {target_device} ({cfg.torch_dtype})...", flush=True)

        load_kwargs: dict[str, Any] = {
            "torch_dtype": target_dtype,
            "trust_remote_code": trust_remote_code,
        }
        if token is not None:
            load_kwargs["token"] = token
        if target_device.type == "cuda":
            load_kwargs["device_map"] = str(target_device)

        model = AutoModelForCausalLM.from_pretrained(model_ref, **load_kwargs)
        if target_device.type != "cuda":
            model = model.to(device=target_device, dtype=target_dtype)
        model.eval()
        loaded_model = True

        if tokenizer is None:
            tok_kwargs: dict[str, Any] = {"trust_remote_code": trust_remote_code}
            if token is not None:
                tok_kwargs["token"] = token
            tokenizer = AutoTokenizer.from_pretrained(model_ref, **tok_kwargs)

    base_config = _extract_base_config(model, base_dir)
    skip_tied_lm_head = exp.is_lm_head_tied(model, base_config)
    gen_cfg = getattr(model, "generation_config", None)

    # 2. Load / build calibration token IDs
    cal_ids = cal_data.load_calibration_tokens(
        calibration=calibration,
        tokenizer=tokenizer,
        n_samples=cfg.n_calib_samples,
        seq_len=cfg.seq_len,
        seed=cfg.seed,
        verbose=verbose,
    )

    # 3. Single-pass activation calibration + dynamic outlier discovery
    all_target_linears = set(
        ch.get_target_linear_names(
            model,
            exclude_modules=cfg.exclude_modules,
            exclude_prefixes=cfg.exclude_prefixes,
        )
    )
    act_stats = ch.collect_activation_stats(
        model,
        cal_ids,
        batch_size=cfg.batch_size,
        exclude_modules=cfg.exclude_modules,
        exclude_prefixes=cfg.exclude_prefixes,
        verbose=verbose,
    )

    dynamic_outliers: list[str] = []
    if cfg.protect_outliers:
        dynamic_outliers = ch.select_outlier_layers(
            act_stats,
            top_k=cfg.outlier_top_k,
            top_k_pct=cfg.outlier_pct,
            min_outlier_ratio=cfg.min_outlier_ratio,
        )
        if verbose:
            print(f"[pyfp4] Dynamically protected {len(dynamic_outliers)} BF16 outlier layers: {dynamic_outliers}", flush=True)

    exclude_set = set(cfg.exclude_modules) | set(dynamic_outliers)
    quant_linears = sorted(all_target_linears - exclude_set)
    if not quant_linears:
        raise ValueError(
            "Found 0 NVFP4-eligible nn.Linear layers to quantize "
            "(all layers were excluded or had dimensions not divisible by 16)."
        )
    exclude_modules = exp.build_complete_exclude_modules(
        model,
        quant_linears,
        base_excludes=list(cfg.exclude_modules) + dynamic_outliers,
    )
    sibling_groups = ops.discover_fused_sibling_groups(quant_linears)

    # 4. Optional W4A4-gated SmoothQuant (only when enabled)
    smooth_report: dict[str, Any] = {"skipped": True}
    if cfg.smooth and cfg.method != "rtn":
        smooth_report = smooth_mod.apply_nvfp4_safe_smoothquant(
            model,
            cal_input_ids=cal_ids,
            act_stats=act_stats,
            exclude_modules=exclude_modules,
            verbose=verbose,
        )
        # If SmoothQuant folded any layers and we are running a non-GPTQ path (e.g. aw_4o6),
        # re-collect activation stats on the smoothed model so input_scale & col_rms stay exact!
        n_folded = sum(int(v) for v in smooth_report.get("accepted", {}).values())
        if n_folded > 0 and cfg.method != "gptq":
            if verbose:
                print(f"[pyfp4] Re-calibrating activation stats after SmoothQuant folded {n_folded} pairs...", flush=True)
            act_stats = ch.collect_activation_stats(
                model,
                cal_ids,
                batch_size=cfg.batch_size,
                exclude_modules=cfg.exclude_modules,
                exclude_prefixes=cfg.exclude_prefixes,
                verbose=verbose,
            )

    # 5. Quantize weights (GPTQ or AW-4/6 / RTN)
    quantized_layers: dict[str, dict[str, torch.Tensor]] = {}
    mean_unweighted_mse = 0.0
    mean_hessian_out_mse: float | None = None
    mean_non_six_pct = 0.0
    aw_fallbacks = 0

    if cfg.method == "gptq":
        # Single CPU snapshot AFTER optional SmoothQuant and BEFORE GPTQ overwrites weights in-place
        export_base_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        quantized_layers, gptq_metrics = gptq_mod.run_sequential_gptq_model(
            model=model,
            cal_input_ids=cal_ids,
            quant_names=quant_linears,
            sibling_groups=sibling_groups,
            damp_pct=cfg.damp_percent,
            batch_size=cfg.batch_size,
            input_scale_policy=cfg.input_scale_policy,
            verbose=verbose,
        )

        # Fallback-quantize any eligible linear outside decoder `layers` (preserving fused sibling invariants)
        missing_outside = sorted(set(quant_linears) - set(quantized_layers.keys()))
        if missing_outside:
            out_groups = ops.discover_fused_sibling_groups(missing_outside)
            out_ws2 = ops.compute_shared_weight_scale_2(
                {m: export_base_sd[f"{m}.weight"] for m in missing_outside}, out_groups, headroom=1.0
            )
            out_amax = {
                m: ops.select_safe_input_amax(act_stats["layers"][m], policy=cfg.input_scale_policy)
                if m in act_stats["layers"]
                else 1.0
                for m in missing_outside
            }
            for grp in out_groups:
                shared_a = max(out_amax[m] for m in grp)
                for m in grp:
                    out_amax[m] = shared_a
            for m in missing_outside:
                lstat = act_stats["layers"].get(m)
                col_rms = lstat["col_rms"].to(device=target_device, dtype=torch.float32) if lstat is not None else None
                qres = ops.quantize_weight_nvfp4(
                    export_base_sd[f"{m}.weight"].to(device=target_device),
                    mode="aw_four_over_six" if col_rms is not None else "four_over_six",
                    col_rms=col_rms,
                    global_scale_override=out_ws2.get(m),
                )
                quantized_layers[m] = {
                    "weight": qres["weight"].contiguous().cpu(),
                    "weight_scale": qres["weight_scale"].contiguous().cpu(),
                    "weight_scale_2": qres["weight_scale_2"].contiguous().cpu(),
                    "input_scale": ops.compute_input_scale(out_amax[m]).contiguous().cpu(),
                }

        mean_unweighted_mse = gptq_metrics["mean_unweighted_mse"]
        mean_hessian_out_mse = gptq_metrics["mean_hessian_out_mse"]
        mean_non_six_pct = gptq_metrics["mean_non_six_blocks_pct"]
        aw_fallbacks = gptq_metrics["aw_4o6_fallbacks"]
    else:
        # Non-GPTQ (`aw_4o6` or `rtn`): zero extra full state_dict CPU copies!
        export_base_sd = model.state_dict()
        op_mode = "aw_four_over_six" if cfg.method == "aw_4o6" else "rtn"

        weights_by_mod = {m: export_base_sd[f"{m}.weight"] for m in quant_linears}
        shared_ws2_map = ops.compute_shared_weight_scale_2(weights_by_mod, sibling_groups, headroom=1.0)

        mod_in_amax: dict[str, float] = {}
        for m in quant_linears:
            if m in act_stats["layers"]:
                mod_in_amax[m] = ops.select_safe_input_amax(act_stats["layers"][m], policy=cfg.input_scale_policy)
            else:
                mod_in_amax[m] = 1.0
        for grp in sibling_groups:
            present = [m for m in grp if m in mod_in_amax]
            if len(present) >= 2:
                shared_amax = max(mod_in_amax[m] for m in present)
                for m in present:
                    mod_in_amax[m] = shared_amax

        tot_mse, tot_non6 = 0.0, 0.0
        for m in quant_linears:
            lstat = act_stats["layers"].get(m)
            col_rms = (
                lstat["col_rms"].to(device=target_device, dtype=torch.float32)
                if (op_mode == "aw_four_over_six" and lstat is not None)
                else None
            )
            eff_mode = op_mode if (col_rms is not None or op_mode != "aw_four_over_six") else "four_over_six"
            qres = ops.quantize_weight_nvfp4(
                export_base_sd[f"{m}.weight"].to(device=target_device),
                mode=eff_mode,
                col_rms=col_rms,
                global_scale_override=shared_ws2_map.get(m),
            )
            quantized_layers[m] = {
                "weight": qres["weight"].contiguous().cpu(),
                "weight_scale": qres["weight_scale"].contiguous().cpu(),
                "weight_scale_2": qres["weight_scale_2"].contiguous().cpu(),
                "input_scale": ops.compute_input_scale(mod_in_amax[m]).contiguous().cpu(),
            }
            tot_mse += qres["stats"]["unweighted_mse"]
            tot_non6 += qres["stats"]["frac_non_six_blocks"]

        n_q = max(len(quant_linears), 1)
        mean_unweighted_mse = tot_mse / n_q
        mean_non_six_pct = round((tot_non6 / n_q) * 100.0, 2)

    # 6. Verified export to output_dir (preserve FP16 when requested; default BF16 for SGLang/vLLM/TRT-LLM)
    export_non_quant_dtype = torch.float16 if target_dtype == torch.float16 else torch.bfloat16
    exp_info = exp.export_nvfp4_checkpoint(
        out_dir=out_path,
        base_config=base_config,
        base_state_dict=export_base_sd,
        quantized_layers=quantized_layers,
        exclude_modules=exclude_modules,
        sibling_groups=sibling_groups,
        method=cfg.method,
        provenance={
            "smoothquant_w4a4_gated": bool(cfg.smooth and cfg.method != "rtn"),
            "gptq_fp64_4stage": cfg.method == "gptq",
            "n_calib_samples": int(cal_ids.shape[0]),
            "seq_len": int(cal_ids.shape[1]),
            "damp_percent": cfg.damp_percent,
            "input_scale_policy": cfg.input_scale_policy,
            "dynamic_outliers": dynamic_outliers,
        },
        base_dir=base_dir,
        tokenizer=tokenizer,
        generation_config=gen_cfg,
        skip_tied_lm_head=skip_tied_lm_head,
        max_shard_bytes=cfg.max_shard_bytes,
        non_quant_dtype=export_non_quant_dtype,
    )

    if loaded_model:
        del model
    del quantized_layers
    gc.collect()
    if target_device.type == "cuda":
        torch.cuda.empty_cache()

    elapsed = round(time.perf_counter() - t_total, 2)
    result = QuantizationResult(
        output_dir=str(out_path),
        method=cfg.method,
        quantized_linears=len(quant_linears),
        total_eligible_linears=len(all_target_linears),
        excluded_modules=exclude_modules,
        dynamic_outliers=dynamic_outliers,
        shard_files=exp_info["shard_files"],
        safetensors_bytes=exp_info["safetensors_bytes"],
        mean_unweighted_mse=mean_unweighted_mse,
        mean_hessian_out_mse=mean_hessian_out_mse,
        mean_non_six_blocks_pct=mean_non_six_pct,
        aw_4o6_fallbacks=aw_fallbacks,
        elapsed_seconds=elapsed,
        smoothquant_report=smooth_report,
        integrity=exp_info["integrity"],
        config=cfg.to_dict(),
    )
    if verbose:
        print(f"[pyfp4] Done: {result}", flush=True)
    return result


def verify_checkpoint(checkpoint_dir: str | Path) -> dict[str, Any]:
    """Verify an exported NVFP4 checkpoint on disk (dtypes, shapes, finiteness, sibling scale parity)."""
    return exp.verify_checkpoint_dir(checkpoint_dir)
