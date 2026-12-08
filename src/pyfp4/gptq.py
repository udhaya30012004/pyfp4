"""Architecture-agnostic FP64-Cholesky sequential GPTQ + Hessian-weighted Adaptive 4/6 engine."""

from __future__ import annotations

import gc
import time
from typing import Any, Iterable, Sequence

import torch
import torch.nn as nn

from . import calibrate as ch
from . import ops


class _CatcherStop(Exception):
    """Sentinel exception to short-circuit forward pass right after capturing layer-0 inputs."""


def _get_decoder_layers_and_prefix(model: nn.Module) -> tuple[nn.ModuleList, str]:
    for name, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) > 0 and (
            name in ("layers", "h", "blocks") or name.endswith((".layers", ".h", ".blocks"))
        ):
            return mod, name
    raise RuntimeError("Could not locate non-empty decoder `layers`/`h`/`blocks` ModuleList for sequential GPTQ.")


def _detach_cpu(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, tuple):
        return tuple(_detach_cpu(x) for x in obj)
    if isinstance(obj, list):
        return [_detach_cpu(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _detach_cpu(v) for k, v in obj.items()}
    return obj


def _slice_batch_kwargs(kwargs_cpu: dict[str, Any], orig_bsz: int, cur_bsz: int, device: torch.device) -> dict[str, Any]:
    """Move captured layer kwargs to ``device``, slicing batch dim (>=2D tensors) for smaller trailing batches."""
    def _adapt(v: Any, key_name: str = "") -> Any:
        if isinstance(v, torch.Tensor):
            if key_name != "cache_position" and cur_bsz < orig_bsz and v.ndim >= 2 and v.shape[0] == orig_bsz:
                return v[:cur_bsz].to(device=device)
            return v.to(device=device)
        if isinstance(v, tuple):
            return tuple(_adapt(x, key_name) for x in v)
        if isinstance(v, list):
            return [_adapt(x, key_name) for x in v]
        if isinstance(v, dict):
            return {k: _adapt(val, k) for k, val in v.items()}
        return v

    out: dict[str, Any] = {}
    for k, v in kwargs_cpu.items():
        if k in ("past_key_value", "past_key_values"):
            continue
        out[k] = _adapt(v, k)
    return out


@torch.no_grad()
def capture_layer0_inputs(
    model: nn.Module,
    cal_input_ids: torch.Tensor,
    batch_size: int = 8,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, dict[str, Any], int]:
    """Architecture-agnostic ``Catcher`` capturing exact inputs & kwargs entering ``layers[0]``."""
    model.eval()
    dev = device or next(model.parameters()).device
    layers, _ = _get_decoder_layers_and_prefix(model)
    n_seqs = cal_input_ids.shape[0]
    inps_chunks: list[torch.Tensor] = []
    captured_kwargs_cpu: dict[str, Any] | None = None
    captured_bsz: int = batch_size

    class _Catcher(nn.Module):
        def __init__(self, wrapped: nn.Module) -> None:
            super().__init__()
            self.wrapped = wrapped

        def __getattr__(self, name: str) -> Any:
            try:
                return super().__getattr__(name)
            except AttributeError:
                return getattr(self.wrapped, name)

        def forward(self, *args: Any, **kwargs: Any) -> Any:
            nonlocal captured_kwargs_cpu, captured_bsz
            hidden = args[0] if len(args) > 0 else kwargs["hidden_states"]
            inps_chunks.append(hidden.detach().cpu())
            if captured_kwargs_cpu is None:
                kw = dict(kwargs)
                kw.pop("hidden_states", None)
                captured_kwargs_cpu = _detach_cpu(kw)
                captured_bsz = int(hidden.shape[0])
            raise _CatcherStop()

    orig_layer0 = layers[0]
    layers[0] = _Catcher(orig_layer0)
    try:
        for start in range(0, n_seqs, batch_size):
            end = min(start + batch_size, n_seqs)
            batch_ids = cal_input_ids[start:end].to(device=dev, dtype=torch.long)
            try:
                model(input_ids=batch_ids, use_cache=False)
            except _CatcherStop:
                pass
    finally:
        layers[0] = orig_layer0

    assert captured_kwargs_cpu is not None and len(inps_chunks) > 0, "Catcher failed to capture layer-0 inputs!"
    inps_cpu = torch.cat(inps_chunks, dim=0).contiguous()

    # Live self-check: verify sequential layer-0 replay matches full model(ids[0:1])
    ref_l0: list[torch.Tensor] = []
    h_ref = layers[0].register_forward_hook(
        lambda _m, _inp, out: ref_l0.append((out[0] if isinstance(out, tuple) else out).detach())
    )
    try:
        model(input_ids=cal_input_ids[0:1].to(device=dev, dtype=torch.long), use_cache=False)
    finally:
        h_ref.remove()

    kw_1 = _slice_batch_kwargs(captured_kwargs_cpu, captured_bsz, 1, dev)
    out_seq = layers[0](inps_cpu[0:1].to(device=dev), **kw_1)
    out_seq_t = out_seq[0] if isinstance(out_seq, tuple) else out_seq
    l0_diff = float((out_seq_t.float() - ref_l0[0].float()).abs().max().item())
    assert torch.isfinite(out_seq_t).all() and l0_diff < 1e-2, (
        f"Catcher layer-0 replay mismatch! max_abs_diff={l0_diff}"
    )
    return inps_cpu, captured_kwargs_cpu, captured_bsz


@torch.no_grad()
def quantize_weight_gptq_nvfp4(
    weight: torch.Tensor,
    H_f64: torch.Tensor,
    damp_pct: float = 0.05,
    outer_block: int = 128,
    candidate_maxes: Sequence[float] = ops.DEFAULT_GPTQ_CANDIDATE_MAXES,
    global_scale_override: torch.Tensor | None = None,
    enable_aw_fallback: bool = True,
) -> dict[str, Any]:
    """Pure-PyTorch FP64-Cholesky Block-16 GPTQ + Hessian-Weighted 4/6 with AW-4/6 safety fallback."""
    device = weight.device
    W_orig = weight.detach().to(device=device, dtype=torch.float32)
    W = W_orig.clone()
    H_mat = H_f64.detach().to(device=device, dtype=torch.float64).clone()
    n_out, k_in = W.shape
    n_blocks = k_in // ops.FP4_BLOCK_SIZE

    diag = torch.diag(H_mat)
    dead = diag <= 0.0
    if dead.any():
        H_mat[dead, dead] = 1.0
        W[:, dead] = 0.0
        diag = torch.diag(H_mat)

    h_diag_f32 = diag.clamp(min=1e-12).to(torch.float32)

    if global_scale_override is not None:
        global_scale = global_scale_override.to(device=device, dtype=torch.float32).reshape(())
    else:
        tensor_amax = W_orig.abs().max()
        global_scale = (tensor_amax / (ops.FP4_E2M1_MAX * ops.FP8_E4M3_MAX)).clamp(min=1e-12).to(torch.float32)

    mean_diag = float(diag.mean().item())
    cur_damp = max(damp_pct * mean_diag, 1e-8)
    diag_idx = torch.arange(k_in, device=device)
    H_inv_chol_f32: torch.Tensor | None = None
    for _attempt in range(8):
        H_damped = H_mat.clone()
        H_damped[diag_idx, diag_idx] += cur_damp
        try:
            L = torch.linalg.cholesky(H_damped)
            H_inv = torch.cholesky_inverse(L)
            H_inv_chol_f64 = torch.linalg.cholesky(H_inv, upper=True)
            if torch.isfinite(H_inv_chol_f64).all():
                H_inv_chol_f32 = H_inv_chol_f64.to(torch.float32)
                break
        except RuntimeError:
            pass
        cur_damp *= 2.5

    h_trace = max(float(diag.sum().item()), 1e-12)
    H_f32_eval = H_mat.to(torch.float32)

    def _hessian_mse(Q_mat: torch.Tensor) -> float:
        delta = W_orig - Q_mat
        return float(((delta @ H_f32_eval) * delta).sum().item() / (n_out * h_trace))

    aw_res = None
    aw_hmse = float("inf")
    if enable_aw_fallback or H_inv_chol_f32 is None:
        col_rms_h = torch.sqrt((h_diag_f32 * 0.5).clamp(min=1e-12))
        aw_res = ops.quantize_weight_nvfp4(
            W_orig,
            mode="aw_four_over_six",
            col_rms=col_rms_h,
            global_scale_override=global_scale,
        )
        aw_hmse = _hessian_mse(aw_res["dequant_weight"])

    if H_inv_chol_f32 is None:
        assert aw_res is not None
        return {
            "weight": aw_res["weight"],
            "weight_scale": aw_res["weight_scale"],
            "weight_scale_2": aw_res["weight_scale_2"],
            "dequant_weight": aw_res["dequant_weight"].to(weight.dtype),
            "stats": {
                "unweighted_mse": aw_res["stats"]["unweighted_mse"],
                "hessian_out_mse": aw_hmse,
                "frac_non_six_blocks": aw_res["stats"]["frac_non_six_blocks"],
                "fallback_aw_4o6": True,
            },
        }

    all_codes = torch.empty((n_out, k_in), dtype=torch.uint8, device=device)
    all_scales = torch.empty((n_out, n_blocks), dtype=torch.float8_e4m3fn, device=device)
    Q_dequant = torch.empty_like(W)
    non_six_count = 0
    total_blocks = n_out * n_blocks

    for i1 in range(0, k_in, outer_block):
        i2 = min(i1 + outer_block, k_in)
        count = i2 - i1

        W1 = W[:, i1:i2].clone()
        Hinv1 = H_inv_chol_f32[i1:i2, i1:i2]
        Err1 = torch.zeros_like(W1)

        for g in range(0, count, ops.FP4_BLOCK_SIZE):
            g_end = g + ops.FP4_BLOCK_SIZE
            col_start = i1 + g
            blk_idx = col_start // ops.FP4_BLOCK_SIZE

            w_blk = W1[:, g:g_end]
            h_blk = h_diag_f32[col_start : col_start + ops.FP4_BLOCK_SIZE]
            _, best_s_fp8, _, chosen_non_six = ops.select_best_block_scale_4o6(
                w_blk,
                global_scale=global_scale,
                candidate_maxes=candidate_maxes,
                col_weights=h_blk,
            )

            all_scales[:, blk_idx] = best_s_fp8
            non_six_count += int(chosen_non_six.sum().item())

            eff_scale = best_s_fp8.to(torch.float32) * global_scale
            safe_eff = torch.where(eff_scale > 0.0, eff_scale, torch.ones_like(eff_scale))
            nz_mask = eff_scale > 0.0

            for j in range(g, g_end):
                w_col = W1[:, j]
                w_sc = torch.where(nz_mask, w_col / safe_eff, torch.zeros_like(w_col))
                q_code = ops.quantize_to_fp4_e2m1_codes(w_sc)
                q_val = ops.decode_fp4_e2m1_codes(q_code) * eff_scale

                all_codes[:, i1 + j] = q_code
                Q_dequant[:, i1 + j] = q_val

                d = Hinv1[j, j].clamp(min=1e-12)
                err = (w_col - q_val) / d
                Err1[:, j] = err
                if j + 1 < count:
                    W1[:, j + 1 :] -= err.unsqueeze(1) * Hinv1[j, j + 1 :].unsqueeze(0)

        if i2 < k_in:
            W[:, i2:] -= Err1 @ H_inv_chol_f32[i1:i2, i2:]

    gptq_finite = bool(
        torch.isfinite(Q_dequant).all().item() and torch.isfinite(all_scales.to(torch.float32)).all().item()
    )
    gptq_hmse = _hessian_mse(Q_dequant) if gptq_finite else float("inf")

    if enable_aw_fallback and aw_res is not None and (not gptq_finite or gptq_hmse > aw_hmse):
        return {
            "weight": aw_res["weight"],
            "weight_scale": aw_res["weight_scale"],
            "weight_scale_2": aw_res["weight_scale_2"],
            "dequant_weight": aw_res["dequant_weight"].to(weight.dtype),
            "stats": {
                "unweighted_mse": aw_res["stats"]["unweighted_mse"],
                "hessian_out_mse": aw_hmse,
                "frac_non_six_blocks": aw_res["stats"]["frac_non_six_blocks"],
                "fallback_aw_4o6": True,
            },
        }

    packed = ops.pack_fp4_nibbles(all_codes)
    unweighted_mse = float((W_orig - Q_dequant).square().mean().item())
    return {
        "weight": packed,
        "weight_scale": all_scales,
        "weight_scale_2": global_scale,
        "dequant_weight": Q_dequant.to(weight.dtype),
        "stats": {
            "unweighted_mse": unweighted_mse,
            "hessian_out_mse": gptq_hmse,
            "frac_non_six_blocks": non_six_count / max(total_blocks, 1),
            "fallback_aw_4o6": False,
        },
    }


def _partition_layer_stages(layer: nn.Module, layer_prefix: str, quant_set: set[str]) -> list[list[tuple[str, nn.Linear]]]:
    """Partition quantizable ``nn.Linear`` submodules inside a decoder layer into causal stages."""
    s1, s2, s3, s4, s5 = [], [], [], [], []
    for sub_name, mod in layer.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        full_name = f"{layer_prefix}.{sub_name}" if sub_name else layer_prefix
        if full_name not in quant_set:
            continue
        leaf = sub_name.rsplit(".", 1)[-1]
        if leaf in ("q_proj", "k_proj", "v_proj"):
            s1.append((full_name, mod))
        elif leaf in ("o_proj",):
            s2.append((full_name, mod))
        elif leaf in ("gate_proj", "up_proj", "w1", "w3"):
            s3.append((full_name, mod))
        elif leaf in ("down_proj", "w2"):
            s4.append((full_name, mod))
        else:
            s5.append((full_name, mod))

    return [stage for stage in (s1, s2, s3, s4, s5) if stage]


@torch.no_grad()
def run_sequential_gptq_model(
    model: nn.Module,
    cal_input_ids: torch.Tensor,
    quant_names: Iterable[str],
    sibling_groups: Sequence[Sequence[str]],
    damp_pct: float = 0.05,
    batch_size: int = 8,
    input_scale_policy: str = "hybrid",
    candidate_maxes: Sequence[float] = ops.DEFAULT_GPTQ_CANDIDATE_MAXES,
    verbose: bool = True,
) -> tuple[dict[str, dict[str, torch.Tensor]], dict[str, Any]]:
    """Run generalized sequential layer-by-layer, 4-stage intra-block FP64-Cholesky GPTQ + 4/6."""
    model.eval()
    device = next(model.parameters()).device
    layers, layers_prefix = _get_decoder_layers_and_prefix(model)
    quant_set = set(quant_names)

    name_to_mod = dict(model.named_modules())
    weights_by_mod = {m: name_to_mod[m].weight for m in quant_set if m in name_to_mod}
    shared_ws2 = ops.compute_shared_weight_scale_2(weights_by_mod, sibling_groups, headroom=1.0)

    mod_to_group: dict[str, list[str]] = {}
    for grp in sibling_groups:
        present = [m for m in grp if m in quant_set]
        if len(present) >= 2:
            for m in present:
                mod_to_group[m] = present

    t0 = time.perf_counter()
    inps_cpu, layer_kwargs_cpu, orig_bsz = capture_layer0_inputs(model, cal_input_ids, batch_size=batch_size, device=device)
    n_seqs = inps_cpu.shape[0]
    top_k = ch.compute_dynamic_top_k(int(cal_input_ids.numel()))

    quantized_layers: dict[str, dict[str, torch.Tensor]] = {}
    tot_mse, tot_hmse, tot_non6, n_q, n_fallbacks = 0.0, 0.0, 0.0, 0, 0

    for layer_idx, layer in enumerate(layers):
        prefix = f"{layers_prefix}.{layer_idx}"
        stages = _partition_layer_stages(layer, prefix, quant_set)

        for stage in stages:
            H_map: dict[str, torch.Tensor] = {}
            sum_sq_map: dict[str, torch.Tensor] = {}
            top_tok_map: dict[str, torch.Tensor | None] = {}
            n_tok_map: dict[str, int] = {}
            batch_cache: dict[tuple[int, tuple[int, ...]], tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]] = {}
            handles = []

            for full_name, mod in stage:
                k_in = mod.in_features
                H_map[full_name] = torch.zeros((k_in, k_in), dtype=torch.float64, device=device)
                sum_sq_map[full_name] = torch.zeros(k_in, dtype=torch.float64, device=device)
                top_tok_map[full_name] = None
                n_tok_map[full_name] = 0

                def _make_stage_hook(fname: str, kdim: int):
                    def _hook(_m, inp):
                        x_raw = inp[0].detach()
                        cache_key = (int(x_raw.data_ptr()), tuple(x_raw.shape))
                        cached = batch_cache.get(cache_key)
                        if cached is None:
                            x32 = x_raw.reshape(-1, kdim).to(torch.float32)
                            nt = int(x32.shape[0])
                            if nt == 0:
                                return
                            gram_f64 = torch.matmul(x32.T, x32).to(torch.float64)
                            col_ss_f64 = (x32 * x32).sum(dim=0, dtype=torch.float64)
                            t_amax = x32.abs().amax(dim=-1)
                            cached = (gram_f64, col_ss_f64, t_amax, nt)
                            batch_cache[cache_key] = cached
                        gram_f64, col_ss_f64, t_amax, nt = cached

                        n_prev = n_tok_map[fname]
                        n_new = n_prev + nt
                        if n_prev > 0:
                            H_map[fname].mul_(float(n_prev) / float(n_new))
                        H_map[fname].add_(gram_f64, alpha=2.0 / float(n_new))
                        sum_sq_map[fname].add_(col_ss_f64)
                        n_tok_map[fname] = n_new

                        prev = top_tok_map[fname]
                        if prev is None:
                            top_tok_map[fname] = torch.topk(t_amax, k=min(top_k, t_amax.numel()), sorted=True).values
                        else:
                            merged = torch.cat([prev, t_amax], dim=0)
                            top_tok_map[fname] = torch.topk(merged, k=min(top_k, merged.numel()), sorted=True).values

                    return _hook

                handles.append(mod.register_forward_pre_hook(_make_stage_hook(full_name, k_in)))

            try:
                for start in range(0, n_seqs, batch_size):
                    end = min(start + batch_size, n_seqs)
                    batch_cache.clear()
                    h_b = inps_cpu[start:end].to(device=device)
                    kw_b = _slice_batch_kwargs(layer_kwargs_cpu, orig_bsz, end - start, device)
                    layer(h_b, **kw_b)
            finally:
                batch_cache.clear()
                for h in handles:
                    h.remove()

            stage_in_amax: dict[str, float] = {}
            for full_name, _mod in stage:
                nt = n_tok_map[full_name]
                if nt == 0 or top_tok_map[full_name] is None:
                    stage_in_amax[full_name] = 1.0
                    continue
                top_cpu = top_tok_map[full_name].cpu()
                absmax = float(top_cpu[0].item())
                rank = min(max(int(round(0.0001 * nt)), 0), top_cpu.numel() - 1)
                p9999 = float(top_cpu[rank].item())
                col_rms = torch.sqrt((sum_sq_map[full_name] / float(nt)).clamp(min=1e-24)).to(torch.float32)
                med_rms = float(col_rms.median().item())
                lstat = {
                    "absmax": absmax,
                    "token_p9999": p9999,
                    "outlier_ratio": absmax / max(med_rms, 1e-12),
                }
                stage_in_amax[full_name] = ops.select_safe_input_amax(lstat, policy=input_scale_policy)

            for full_name, _mod in stage:
                grp = mod_to_group.get(full_name)
                if grp:
                    present_vals = [stage_in_amax[m] for m in grp if m in stage_in_amax]
                    if present_vals:
                        stage_in_amax[full_name] = max(present_vals)

            for full_name, mod in stage:
                qres = quantize_weight_gptq_nvfp4(
                    mod.weight.data,
                    H_map[full_name],
                    damp_pct=damp_pct,
                    outer_block=128,
                    candidate_maxes=candidate_maxes,
                    global_scale_override=shared_ws2.get(full_name),
                    enable_aw_fallback=True,
                )
                in_scale = ops.compute_input_scale(stage_in_amax[full_name])
                quantized_layers[full_name] = {
                    "weight": qres["weight"].contiguous().cpu(),
                    "weight_scale": qres["weight_scale"].contiguous().cpu(),
                    "weight_scale_2": qres["weight_scale_2"].contiguous().cpu(),
                    "input_scale": in_scale.contiguous().cpu(),
                }
                mod.weight.data.copy_(qres["dequant_weight"])

                tot_mse += qres["stats"]["unweighted_mse"]
                tot_hmse += qres["stats"]["hessian_out_mse"]
                tot_non6 += qres["stats"]["frac_non_six_blocks"]
                if qres["stats"]["fallback_aw_4o6"]:
                    n_fallbacks += 1
                n_q += 1

            del H_map, sum_sq_map, top_tok_map
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if layer_idx + 1 < len(layers):
            for start in range(0, n_seqs, batch_size):
                end = min(start + batch_size, n_seqs)
                h_b = inps_cpu[start:end].to(device=device)
                kw_b = _slice_batch_kwargs(layer_kwargs_cpu, orig_bsz, end - start, device)
                out = layer(h_b, **kw_b)
                h_next = out[0] if isinstance(out, tuple) else out
                inps_cpu[start:end] = h_next.detach().cpu()

        if verbose and ((layer_idx + 1) % max(1, len(layers) // 4) == 0 or (layer_idx + 1) == len(layers)):
            print(
                f"  [pyfp4.gptq] layer {layer_idx + 1:2d}/{len(layers)} done | "
                f"fallbacks={n_fallbacks}/{n_q} | elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    del inps_cpu
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    metrics = {
        "quantized_linears": n_q,
        "aw_4o6_fallbacks": n_fallbacks,
        "mean_unweighted_mse": tot_mse / max(n_q, 1),
        "mean_hessian_out_mse": tot_hmse / max(n_q, 1),
        "mean_non_six_blocks_pct": round((tot_non6 / max(n_q, 1)) * 100.0, 2),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    return quantized_layers, metrics
