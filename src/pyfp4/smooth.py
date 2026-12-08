"""NVFP4 micro-block-safe, W4A4-gated offline SmoothQuant."""

from __future__ import annotations

import time
from typing import Any, Iterable

import torch
import torch.nn as nn

from . import ops


def _extract_logits(output: Any) -> torch.Tensor:
    """Safely extract logits tensor from either a HF CausalLMOutput or raw tensor/tuple."""
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "logits"):
        return output.logits
    if isinstance(output, (tuple, list)) and len(output) > 0 and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(f"Unsupported model output type for logits extraction: {type(output).__name__}")


def _is_gemma_rmsnorm(norm_mod: nn.Module, model_type: str = "") -> bool:
    cls_name = type(norm_mod).__name__.lower()
    if "gemma" in cls_name:
        return True
    if "gemma" in model_type.lower() and "rmsnorm" in cls_name:
        return True
    return False


def _fold_norm_divide(norm_mod: nn.Module, s: torch.Tensor, is_gemma: bool) -> None:
    """In-place divide norm output by channel scale ``s`` (``[K]``), handling Gemma ``(1+w)`` & biases."""
    orig_dtype = norm_mod.weight.dtype
    w_f32 = norm_mod.weight.data.to(torch.float32)
    if is_gemma:
        norm_mod.weight.data = ((1.0 + w_f32) / s - 1.0).to(orig_dtype)
    else:
        norm_mod.weight.data = (w_f32 / s).to(orig_dtype)
    if getattr(norm_mod, "bias", None) is not None:
        b_dtype = norm_mod.bias.dtype
        norm_mod.bias.data = (norm_mod.bias.data.to(torch.float32) / s).to(b_dtype)


def _fold_linear_in_multiply(linears: Iterable[nn.Linear], s: torch.Tensor) -> None:
    """In-place multiply linear input columns by ``s`` (``[K]``)."""
    s_row = s.unsqueeze(0)
    for lin in linears:
        orig_dtype = lin.weight.dtype
        lin.weight.data = (lin.weight.data.to(torch.float32) * s_row).to(orig_dtype)


def _fold_up_down_pair(up_proj: nn.Linear, down_proj: nn.Linear, s: torch.Tensor) -> None:
    """In-place fold ``up_proj`` rows ``/ s`` and ``down_proj`` cols ``* s`` (including ``up_proj.bias``)."""
    up_dtype = up_proj.weight.dtype
    down_dtype = down_proj.weight.dtype
    up_proj.weight.data = (up_proj.weight.data.to(torch.float32) / s.unsqueeze(1)).to(up_dtype)
    if up_proj.bias is not None:
        up_proj.bias.data = (up_proj.bias.data.to(torch.float32) / s).to(up_proj.bias.dtype)
    down_proj.weight.data = (down_proj.weight.data.to(torch.float32) * s.unsqueeze(0)).to(down_dtype)


@torch.no_grad()
def _eval_w4a4_pair_mse(
    x_probe: torch.Tensor,
    weights: list[torch.Tensor],
    s: torch.Tensor,
    input_amax_vec: torch.Tensor,
) -> float:
    """Evaluate simulated NVFP4 W4A4 output MSE for sibling linear weights sharing input ``x_probe``."""
    x_s = x_probe / s.unsqueeze(0)
    act_amax = float((input_amax_vec / s).max().item())
    in_scale = ops.compute_input_scale(act_amax)
    x_hat = ops.quantize_nvfp4_activation_fake(x_s, in_scale)

    w_scaled_list = [w * s.unsqueeze(0) for w in weights]
    g_amax = max(float(ws.abs().max().item()) for ws in w_scaled_list)
    ws2 = torch.tensor(
        g_amax / (ops.FP4_E2M1_MAX * ops.FP8_E4M3_MAX),
        dtype=torch.float32,
        device=x_probe.device,
    ).clamp(min=1e-12)

    total_mse = 0.0
    for w_orig, w_s in zip(weights, w_scaled_list):
        qres = ops.quantize_weight_nvfp4(w_s, mode="four_over_six", global_scale_override=ws2)
        w_hat = qres["dequant_weight"]
        y_ref = x_probe @ w_orig.T
        y_q = x_hat @ w_hat.T
        total_mse += float((y_ref - y_q).square().mean().item())
    return total_mse / max(len(weights), 1)


def _get_decoder_layers_and_prefix(model: nn.Module) -> tuple[nn.ModuleList | None, str]:
    """Generically locate decoder ``layers``/``h``/``blocks`` ModuleList and its exact module path prefix."""
    for name, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) > 0 and (
            name in ("layers", "h", "blocks") or name.endswith((".layers", ".h", ".blocks"))
        ):
            return mod, name
    return None, ""


@torch.no_grad()
def apply_nvfp4_safe_smoothquant(
    model: nn.Module,
    cal_input_ids: torch.Tensor,
    act_stats: dict[str, Any],
    exclude_modules: Iterable[str] = (),
    probe_seqs: int = 4,
    probe_tokens_per_layer: int = 1024,
    alpha_grid_norm: tuple[float, ...] = (0.0, 0.25, 0.50),
    alpha_grid_down: tuple[float, ...] = (0.0, 0.25, 0.50, 0.75),
    max_scale_norm: float = 4.0,
    max_scale_down: float = 8.0,
    min_rel_improvement: float = 0.01,
    verbose: bool = True,
) -> dict[str, Any]:
    """Apply W4A4 block-16-gated offline SmoothQuant folding across all decoder layers."""
    model.eval()
    device = next(model.parameters()).device
    exclude_set = set(exclude_modules)
    layers, layers_prefix = _get_decoder_layers_and_prefix(model)
    if layers is None:
        return {"skipped": True, "reason": "Could not locate decoder layers ModuleList"}

    model_type = str(getattr(getattr(model, "config", None), "model_type", ""))
    t0 = time.perf_counter()

    n_probe = min(probe_seqs, int(cal_input_ids.shape[0]))
    probe_ids = cal_input_ids[:n_probe, : min(512, cal_input_ids.shape[1])].to(device=device, dtype=torch.long)
    probes: dict[str, torch.Tensor] = {}
    handles = []

    def _make_probe_hook(key: str):
        def _hook(_m, inp):
            x = inp[0].detach().reshape(-1, inp[0].shape[-1]).to(torch.float32)
            if x.shape[0] > probe_tokens_per_layer:
                step = max(1, x.shape[0] // probe_tokens_per_layer)
                x = x[::step][:probe_tokens_per_layer]
            probes[key] = x.cpu()

        return _hook

    for i, layer in enumerate(layers):
        attn = getattr(layer, "self_attn", None)
        mlp = getattr(layer, "mlp", None)
        if attn is not None and hasattr(attn, "q_proj"):
            handles.append(attn.q_proj.register_forward_pre_hook(_make_probe_hook(f"L{i}.attn")))
        if mlp is not None and hasattr(mlp, "gate_proj"):
            handles.append(mlp.gate_proj.register_forward_pre_hook(_make_probe_hook(f"L{i}.mlp")))
        if mlp is not None and hasattr(mlp, "down_proj"):
            handles.append(mlp.down_proj.register_forward_pre_hook(_make_probe_hook(f"L{i}.down")))

    try:
        ref_logits_cpu = _extract_logits(model(input_ids=probe_ids[:1], use_cache=False)).detach().to(torch.float32).cpu()
        if n_probe > 1:
            model(input_ids=probe_ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    layers_stats = act_stats.get("layers", {})
    n_accepted = {"attn": 0, "mlp": 0, "down": 0}
    n_tested = {"attn": 0, "mlp": 0, "down": 0}
    down_logs: list[dict[str, Any]] = []

    for i, layer in enumerate(layers):
        prefix = f"{layers_prefix}.{i}"
        attn = getattr(layer, "self_attn", None)
        mlp = getattr(layer, "mlp", None)

        # Pair 1: input_layernorm <-> (q_proj, k_proj, v_proj)
        in_norm = getattr(layer, "input_layernorm", None)
        qkv_names = [f"{prefix}.self_attn.{p}" for p in ("q_proj", "k_proj", "v_proj")]
        if (
            in_norm is not None
            and attn is not None
            and all(hasattr(attn, p) for p in ("q_proj", "k_proj", "v_proj"))
            and f"L{i}.attn" in probes
            and all(n in layers_stats and n not in exclude_set for n in qkv_names)
        ):
            n_tested["attn"] += 1
            qkv = [attn.q_proj, attn.k_proj, attn.v_proj]
            w_list = [m.weight.detach().to(device=device, dtype=torch.float32) for m in qkv]
            x_max = layers_stats[f"{prefix}.self_attn.q_proj"]["col_absmax"].to(device=device, dtype=torch.float32).clamp(min=1e-5)
            w_max = torch.stack([w.abs().amax(dim=0) for w in w_list], dim=0).amax(dim=0).clamp(min=1e-5)
            x_p = probes[f"L{i}.attn"].to(device=device)

            ones = torch.ones_like(x_max)
            base_mse = _eval_w4a4_pair_mse(x_p, w_list, ones, x_max)
            best_mse, best_s, best_a = base_mse, ones, 0.0
            for alpha in alpha_grid_norm:
                if alpha == 0.0:
                    continue
                s_cand = (x_max.pow(alpha) / w_max.pow(1.0 - alpha)).clamp(min=1.0 / max_scale_norm, max=max_scale_norm)
                mse = _eval_w4a4_pair_mse(x_p, w_list, s_cand, x_max)
                if mse < best_mse:
                    best_mse, best_s, best_a = mse, s_cand, alpha

            if best_a > 0.0 and best_mse < base_mse * (1.0 - min_rel_improvement):
                _fold_norm_divide(in_norm, best_s, is_gemma=_is_gemma_rmsnorm(in_norm, model_type))
                _fold_linear_in_multiply(qkv, best_s)
                n_accepted["attn"] += 1

        # Pair 2: post_attention_layernorm (or Gemma pre_feedforward_layernorm) <-> (gate_proj, up_proj)
        mlp_norm = getattr(layer, "pre_feedforward_layernorm", None) or getattr(layer, "post_attention_layernorm", None)
        gu_names = [f"{prefix}.mlp.{p}" for p in ("gate_proj", "up_proj")]
        mlp_fold_s: torch.Tensor | None = None
        mlp_x_max: torch.Tensor | None = None
        if (
            mlp_norm is not None
            and mlp is not None
            and all(hasattr(mlp, p) for p in ("gate_proj", "up_proj"))
            and f"L{i}.mlp" in probes
            and all(n in layers_stats and n not in exclude_set for n in gu_names)
        ):
            n_tested["mlp"] += 1
            gu = [mlp.gate_proj, mlp.up_proj]
            w_list = [m.weight.detach().to(device=device, dtype=torch.float32) for m in gu]
            x_max = layers_stats[f"{prefix}.mlp.gate_proj"]["col_absmax"].to(device=device, dtype=torch.float32).clamp(min=1e-5)
            mlp_x_max = x_max
            w_max = torch.stack([w.abs().amax(dim=0) for w in w_list], dim=0).amax(dim=0).clamp(min=1e-5)
            x_p = probes[f"L{i}.mlp"].to(device=device)

            ones = torch.ones_like(x_max)
            base_mse = _eval_w4a4_pair_mse(x_p, w_list, ones, x_max)
            best_mse, best_s, best_a = base_mse, ones, 0.0
            for alpha in alpha_grid_norm:
                if alpha == 0.0:
                    continue
                s_cand = (x_max.pow(alpha) / w_max.pow(1.0 - alpha)).clamp(min=1.0 / max_scale_norm, max=max_scale_norm)
                mse = _eval_w4a4_pair_mse(x_p, w_list, s_cand, x_max)
                if mse < best_mse:
                    best_mse, best_s, best_a = mse, s_cand, alpha

            if best_a > 0.0 and best_mse < base_mse * (1.0 - min_rel_improvement):
                _fold_norm_divide(mlp_norm, best_s, is_gemma=_is_gemma_rmsnorm(mlp_norm, model_type))
                _fold_linear_in_multiply(gu, best_s)
                mlp_fold_s = best_s
                n_accepted["mlp"] += 1

        # Pair 3: up_proj (rows) <-> down_proj (cols) — ONLY if down_proj is NOT excluded
        down_full = f"{prefix}.mlp.down_proj"
        up_full = f"{prefix}.mlp.up_proj"
        if (
            mlp is not None
            and all(hasattr(mlp, p) for p in ("gate_proj", "up_proj", "down_proj"))
            and down_full not in exclude_set
            and up_full not in exclude_set
            and f"L{i}.down" in probes
            and f"L{i}.mlp" in probes
            and down_full in layers_stats
            and up_full in layers_stats
        ):
            n_tested["down"] += 1
            w_down = mlp.down_proj.weight.detach().to(device=device, dtype=torch.float32)
            w_up = mlp.up_proj.weight.detach().to(device=device, dtype=torch.float32)
            w_gate = mlp.gate_proj.weight.detach().to(device=device, dtype=torch.float32)
            x_max_d = layers_stats[down_full]["col_absmax"].to(device=device, dtype=torch.float32).clamp(min=1e-5)
            w_col_max = w_down.abs().amax(dim=0).clamp(min=1e-5)
            w_glob_max = float(w_down.abs().max().item())
            x_p = probes[f"L{i}.down"].to(device=device)
            x_mlp_p = probes[f"L{i}.mlp"].to(device=device)
            if mlp_fold_s is not None and mlp_x_max is not None:
                # Account for Pair 2 folding: norm output was divided by mlp_fold_s
                x_mlp_p = x_mlp_p / mlp_fold_s.unsqueeze(0)
                up_in_amax = float((mlp_x_max / mlp_fold_s).max().item())
            else:
                up_in_amax = float(layers_stats[up_full]["absmax"])
            up_in_scale = ops.compute_input_scale(up_in_amax)
            x_mlp_hat = ops.quantize_nvfp4_activation_fake(x_mlp_p, up_in_scale)
            y_up_ref = x_mlp_p @ w_up.T
            ws2_gu = torch.tensor(
                max(float(w_gate.abs().max().item()), float(w_up.abs().max().item()))
                / (ops.FP4_E2M1_MAX * ops.FP8_E4M3_MAX),
                dtype=torch.float32,
                device=device,
            ).clamp(min=1e-12)

            def _eval_up_rel_err(s_vec: torch.Tensor) -> float:
                w_up_s = w_up / s_vec.unsqueeze(1)
                q_up = ops.quantize_weight_nvfp4(w_up_s, mode="four_over_six", global_scale_override=ws2_gu)
                y_up_q = (x_mlp_hat @ q_up["dequant_weight"].T) * s_vec.unsqueeze(0)
                return float((y_up_ref - y_up_q).square().mean().item())

            ones = torch.ones_like(x_max_d)
            base_down_mse = _eval_w4a4_pair_mse(x_p, [w_down], ones, x_max_d)
            base_up_mse = max(_eval_up_rel_err(ones), 1e-12)
            best_score, best_down_mse, best_s, best_a = 1.0, base_down_mse, ones, 0.0
            s_cap = (2.0 * w_glob_max / w_col_max).clamp(min=1.0, max=max_scale_down)
            for alpha in alpha_grid_down:
                if alpha == 0.0:
                    continue
                s_raw = x_max_d.pow(alpha) / w_col_max.pow(1.0 - alpha)
                s_cand = torch.minimum(s_raw.clamp(min=1.0, max=max_scale_down), s_cap)
                d_mse = _eval_w4a4_pair_mse(x_p, [w_down], s_cand, x_max_d)
                u_mse = _eval_up_rel_err(s_cand)
                if u_mse > base_up_mse * 1.15:
                    continue
                score = 0.7 * (d_mse / max(base_down_mse, 1e-12)) + 0.3 * (u_mse / base_up_mse)
                if score < best_score:
                    best_score, best_down_mse, best_s, best_a = score, d_mse, s_cand, alpha

            if best_a > 0.0 and best_score < (1.0 - min_rel_improvement):
                _fold_up_down_pair(mlp.up_proj, mlp.down_proj, best_s)
                n_accepted["down"] += 1
                down_logs.append(
                    {
                        "layer": down_full,
                        "alpha": best_a,
                        "max_s": round(float(best_s.max().item()), 2),
                        "w4a4_mse_rel": round(best_down_mse / max(base_down_mse, 1e-12), 4),
                        "joint_score": round(best_score, 4),
                    }
                )

    new_logits_cpu = _extract_logits(model(input_ids=probe_ids[:1], use_cache=False)).detach().to(torch.float32).cpu()
    max_diff = float((ref_logits_cpu - new_logits_cpu).abs().max().item())
    mean_diff = float((ref_logits_cpu - new_logits_cpu).abs().mean().item())
    elapsed = round(time.perf_counter() - t0, 2)

    if verbose:
        print(
            f"[pyfp4.smooth] W4A4-gated SmoothQuant done in {elapsed}s | "
            f"accepted: attn={n_accepted['attn']}/{n_tested['attn']}, "
            f"mlp={n_accepted['mlp']}/{n_tested['mlp']}, "
            f"down={n_accepted['down']}/{n_tested['down']} | "
            f"BF16 check: mean_diff={mean_diff:.5f}, max_diff={max_diff:.4f}",
            flush=True,
        )
    assert mean_diff < 0.05, f"NVFP4-safe SmoothQuant broke BF16 equivalence! mean_diff={mean_diff}"

    return {
        "elapsed_seconds": elapsed,
        "accepted": n_accepted,
        "tested": n_tested,
        "mean_logit_diff_bf16": round(mean_diff, 6),
        "max_logit_diff_bf16": round(max_diff, 5),
        "down_proj_folded": down_logs[:10],
    }
