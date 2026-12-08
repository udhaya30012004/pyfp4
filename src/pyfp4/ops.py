"""Pure-PyTorch Blackwell NVFP4 core operations (FP4 E2M1 + two-level FP8 E4M3 / FP32 scaling).

Matches NVIDIA's ``modelopt_fp4`` wire format used natively by SGLang, vLLM, and TensorRT-LLM:
  * ``weight``         : ``torch.uint8``          ``[N, K // 2]``  (even col -> low nibble, odd -> high nibble)
  * ``weight_scale``   : ``torch.float8_e4m3fn``  ``[N, K // 16]`` (per-block-16 local scale, max = 448.0)
  * ``weight_scale_2`` : ``torch.float32``        ``[]``           (per-tensor global scale = max|W| / (6 * 448))
  * ``input_scale``    : ``torch.float32``        ``[]``           (per-tensor activation scale = amax|X| / (6 * 448))
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable, Mapping, Sequence

import torch

# Hardware format constants (Blackwell SM100 / SM120 NVFP4)
FP4_BLOCK_SIZE: int = 16
FP4_E2M1_MAX: float = 6.0
FP8_E4M3_MAX: float = 448.0

FP4_E2M1_LUT: tuple[float, ...] = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)

# Bidirectional grid: <6.0 captures Four-Over-Six; >6.0 captures AWQ outlier clipping
DEFAULT_AW_CANDIDATE_MAXES: tuple[float, ...] = (6.0, 4.0, 5.0, 4.5, 3.5, 7.0, 8.0, 9.5)
DEFAULT_GPTQ_CANDIDATE_MAXES: tuple[float, ...] = (6.0, 4.0, 5.0, 4.5, 3.5)

# Standard SGLang / vLLM / TensorRT-LLM fused sibling projection sets sharing the same parent module
FUSED_SIBLING_PATTERNS: tuple[tuple[str, ...], ...] = (
    ("q_proj", "k_proj", "v_proj"),
    ("gate_proj", "up_proj"),
    ("w1", "w3"),  # Mixtral-style SwiGLU gate/up
)

_LUT_CACHE: dict[torch.device, torch.Tensor] = {}


def quantize_to_fp4_e2m1_codes(x: torch.Tensor) -> torch.Tensor:
    """Quantize a floating-point tensor to 4-bit FP4 E2M1 codes stored in ``torch.uint8`` (0..15).

    Uses exact IEEE-754 Round-to-Nearest-Even (RNE) tie-breaking.
    """
    x_f32 = x.to(torch.float32)
    sign_bit = torch.signbit(x_f32).to(torch.uint8) << 3
    ax = x_f32.abs()

    mag = torch.zeros_like(ax, dtype=torch.uint8)
    mag = mag + (ax > 0.25).to(torch.uint8)   # -> 1 (0.5)
    mag = mag + (ax >= 0.75).to(torch.uint8)  # -> 2 (1.0)
    mag = mag + (ax > 1.25).to(torch.uint8)   # -> 3 (1.5)
    mag = mag + (ax >= 1.75).to(torch.uint8)  # -> 4 (2.0)
    mag = mag + (ax > 2.50).to(torch.uint8)   # -> 5 (3.0)
    mag = mag + (ax >= 3.50).to(torch.uint8)  # -> 6 (4.0)
    mag = mag + (ax > 5.00).to(torch.uint8)   # -> 7 (6.0)

    return sign_bit | mag


def decode_fp4_e2m1_codes(codes: torch.Tensor) -> torch.Tensor:
    """Decode ``uint8`` 4-bit E2M1 codes (0..15) back to ``float32`` values (cached LUT per device)."""
    lut = _LUT_CACHE.get(codes.device)
    if lut is None:
        lut = torch.tensor(FP4_E2M1_LUT, dtype=torch.float32, device=codes.device)
        _LUT_CACHE[codes.device] = lut
    return lut[codes.to(torch.long)]


def pack_fp4_nibbles(codes: torch.Tensor) -> torch.Tensor:
    """Pack two 4-bit E2M1 codes along the last dimension into one ``uint8`` byte (even->low, odd->high)."""
    if codes.shape[-1] % 2 != 0:
        raise ValueError(f"Last dimension must be even for FP4 nibble packing, got {codes.shape[-1]}")
    c = codes.to(torch.uint8) & 0x0F
    low = c[..., 0::2]
    high = c[..., 1::2]
    return low | (high << 4)


def unpack_fp4_nibbles(packed: torch.Tensor) -> torch.Tensor:
    """Unpack ``uint8`` ``[..., K // 2]`` back into 4-bit E2M1 codes ``[..., K]`` (values 0..15)."""
    low = packed & 0x0F
    high = (packed >> 4) & 0x0F
    out = torch.empty((*packed.shape[:-1], packed.shape[-1] * 2), dtype=torch.uint8, device=packed.device)
    out[..., 0::2] = low
    out[..., 1::2] = high
    return out


def dequantize_nvfp4_weight(
    packed_weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_scale_2: torch.Tensor,
    block_size: int = FP4_BLOCK_SIZE,
) -> torch.Tensor:
    """Reconstruct FP32 weight matrix from NVFP4 wire tensors."""
    codes = unpack_fp4_nibbles(packed_weight)
    q_vals = decode_fp4_e2m1_codes(codes)
    n_out, k_in = q_vals.shape
    q_blocks = q_vals.reshape(n_out, k_in // block_size, block_size)
    eff_scale = weight_scale.to(torch.float32) * weight_scale_2.to(torch.float32)
    w_hat = q_blocks * eff_scale.unsqueeze(-1)
    return w_hat.reshape(n_out, k_in)


@torch.no_grad()
def quantize_nvfp4_activation_fake(
    x: torch.Tensor,
    input_scale: torch.Tensor | float,
    block_size: int = FP4_BLOCK_SIZE,
) -> torch.Tensor:
    """Exact Blackwell NVFP4 runtime activation quantization simulation (W4A4)."""
    orig_shape = x.shape
    k_in = orig_shape[-1]
    if k_in % block_size != 0:
        raise ValueError(f"Activation last dim K={k_in} must be divisible by {block_size}")

    x_f32 = x.to(torch.float32)
    x_blocks = x_f32.reshape(-1, k_in // block_size, block_size)
    g_scale = (
        input_scale.to(device=x_f32.device, dtype=torch.float32).reshape(())
        if isinstance(input_scale, torch.Tensor)
        else torch.tensor(float(input_scale), device=x_f32.device, dtype=torch.float32)
    ).clamp(min=1e-12)

    blk_amax = x_blocks.abs().amax(dim=-1)
    denom = (FP4_E2M1_MAX * g_scale).clamp(min=1e-30)
    s_fp8 = (blk_amax / denom).clamp(min=0.0, max=FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    eff = s_fp8.to(torch.float32) * g_scale
    safe_eff = torch.where(eff > 0.0, eff, torch.ones_like(eff))

    x_sc = torch.where(eff.unsqueeze(-1) > 0.0, x_blocks / safe_eff.unsqueeze(-1), torch.zeros_like(x_blocks))
    codes = quantize_to_fp4_e2m1_codes(x_sc)
    x_hat = decode_fp4_e2m1_codes(codes) * eff.unsqueeze(-1)
    return x_hat.reshape(orig_shape)


def discover_fused_sibling_groups(quant_names: Iterable[str]) -> list[list[str]]:
    """Generically discover all fused sibling groups from module names (dense + MoE + Mixtral)."""
    by_parent: dict[str, dict[str, str]] = defaultdict(dict)
    for full_name in quant_names:
        if "." in full_name:
            parent, leaf = full_name.rsplit(".", 1)
        else:
            parent, leaf = "", full_name
        by_parent[parent][leaf] = full_name

    groups: list[list[str]] = []
    for parent in sorted(by_parent.keys()):
        children = by_parent[parent]
        for pattern in FUSED_SIBLING_PATTERNS:
            matched = [children[leaf] for leaf in pattern if leaf in children]
            if len(matched) >= 2:
                groups.append(matched)
    return groups


def compute_shared_weight_scale_2(
    weights_by_mod: Mapping[str, torch.Tensor],
    sibling_groups: Sequence[Sequence[str]],
    headroom: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Compute unified FP32 ``weight_scale_2`` for every fused sibling group (cloned for safetensors safety)."""
    shared_map: dict[str, torch.Tensor] = {}
    for group in sibling_groups:
        present = [m for m in group if m in weights_by_mod]
        if len(present) < 2:
            continue
        g_amax = max(float(weights_by_mod[m].detach().abs().max().item()) for m in present)
        ws2 = torch.tensor(
            (g_amax * headroom) / (FP4_E2M1_MAX * FP8_E4M3_MAX),
            dtype=torch.float32,
        ).clamp(min=1e-12)
        for m in present:
            shared_map[m] = ws2.clone()
    return shared_map


def select_safe_input_amax(
    lstat: Mapping[str, Any],
    policy: str = "hybrid",
    outlier_ratio_thresh: float = 100.0,
    min_absmax_ratio: float = 0.5,
) -> float:
    """Select calibration activation amax for ``input_scale = amax / (6.0 * 448.0)``."""
    absmax = float(lstat["absmax"])
    if policy == "absmax":
        return absmax
    if policy == "token_p9999":
        return float(lstat.get("token_p9999", absmax))
    if policy == "hybrid":
        ratio = float(lstat.get("outlier_ratio", 0.0))
        if ratio < outlier_ratio_thresh:
            return absmax
        p9999 = float(lstat.get("token_p9999", absmax))
        return max(p9999, min_absmax_ratio * absmax)
    raise ValueError(f"Unknown input_scale policy: {policy!r}. Expected 'absmax', 'token_p9999', or 'hybrid'.")


def compute_input_scale(act_amax: float | torch.Tensor) -> torch.Tensor:
    """Compute global FP32 activation scale: ``amax_cal(|X|) / (6.0 * 448.0)``."""
    if isinstance(act_amax, torch.Tensor):
        val = act_amax.to(torch.float32)
    else:
        val = torch.tensor(float(act_amax), dtype=torch.float32)
    return (val / (FP4_E2M1_MAX * FP8_E4M3_MAX)).clamp(min=1e-12)


def _quantize_blocks_for_max(
    w_blocks: torch.Tensor,
    block_amax: torch.Tensor,
    global_scale: torch.Tensor,
    target_max: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    denom = (target_max * global_scale).clamp(min=1e-30)
    s_raw = (block_amax / denom).clamp(min=0.0, max=FP8_E4M3_MAX)
    s_fp8 = s_raw.to(torch.float8_e4m3fn)

    eff_scale = s_fp8.to(torch.float32) * global_scale
    safe_eff = torch.where(eff_scale > 0.0, eff_scale, torch.ones_like(eff_scale))

    w_scaled = torch.where(eff_scale.unsqueeze(-1) > 0.0, w_blocks / safe_eff.unsqueeze(-1), torch.zeros_like(w_blocks))
    codes = quantize_to_fp4_e2m1_codes(w_scaled)
    w_hat = decode_fp4_e2m1_codes(codes) * eff_scale.unsqueeze(-1)
    return codes, s_fp8, w_hat


@torch.no_grad()
def select_best_block_scale_4o6(
    w_blk: torch.Tensor,
    global_scale: torch.Tensor,
    candidate_maxes: Sequence[float] = DEFAULT_GPTQ_CANDIDATE_MAXES,
    col_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select optimal FP8 E4M3 scale for a single 16-column block ``w_blk`` of shape ``[N, 16]``."""
    blk_amax = w_blk.abs().amax(dim=-1)
    w_vec = None
    if col_weights is not None:
        cw = col_weights.to(device=w_blk.device, dtype=torch.float32).reshape(1, -1).clamp(min=1e-12)
        w_vec = cw / cw.mean().clamp(min=1e-12)

    best_codes, best_s_fp8, best_w_hat = _quantize_blocks_for_max(w_blk, blk_amax, global_scale, candidate_maxes[0])
    diff_sq = (w_blk - best_w_hat).square()
    best_err = (diff_sq * w_vec).sum(dim=-1) if w_vec is not None else diff_sq.sum(dim=-1)
    chosen_non_six = torch.zeros(w_blk.shape[0], dtype=torch.bool, device=w_blk.device)

    for cand_max in candidate_maxes[1:]:
        c_codes, c_s_fp8, c_w_hat = _quantize_blocks_for_max(w_blk, blk_amax, global_scale, cand_max)
        c_diff_sq = (w_blk - c_w_hat).square()
        c_err = (c_diff_sq * w_vec).sum(dim=-1) if w_vec is not None else c_diff_sq.sum(dim=-1)
        better = c_err < best_err
        if better.any():
            b2d = better.unsqueeze(-1)
            best_codes = torch.where(b2d, c_codes, best_codes)
            best_s_fp8 = torch.where(better, c_s_fp8, best_s_fp8)
            best_w_hat = torch.where(b2d, c_w_hat, best_w_hat)
            best_err = torch.where(better, c_err, best_err)
            chosen_non_six = chosen_non_six | better

    return best_codes, best_s_fp8, best_w_hat, chosen_non_six


@torch.no_grad()
def quantize_weight_nvfp4(
    weight: torch.Tensor,
    mode: str = "rtn",
    col_rms: torch.Tensor | None = None,
    candidate_maxes: Sequence[float] | None = None,
    block_size: int = FP4_BLOCK_SIZE,
    global_scale_override: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Quantize a 2D Linear weight matrix ``[N, K]`` to exact ``modelopt_fp4`` wire tensors."""
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix [N, K], got shape {tuple(weight.shape)}")
    n_out, k_in = weight.shape
    if k_in % block_size != 0:
        raise ValueError(f"Input dimension K={k_in} must be divisible by block_size={block_size}")

    w_f32 = weight.to(torch.float32)
    n_blocks = k_in // block_size
    w_blocks = w_f32.reshape(n_out, n_blocks, block_size)

    if global_scale_override is not None:
        global_scale = global_scale_override.to(device=w_f32.device, dtype=torch.float32).reshape(())
    else:
        tensor_amax = w_f32.abs().max()
        global_scale = (tensor_amax / (FP4_E2M1_MAX * FP8_E4M3_MAX)).clamp(min=1e-12).to(torch.float32)

    block_amax = w_blocks.abs().amax(dim=-1)

    if mode == "rtn":
        grid = (6.0,)
        weight_vec = None
    elif mode == "four_over_six":
        grid = tuple(candidate_maxes) if candidate_maxes is not None else (6.0, 4.0)
        weight_vec = None
    elif mode == "aw_four_over_six":
        if col_rms is None:
            raise ValueError("`col_rms` (shape [K]) is required for mode='aw_four_over_six'")
        if col_rms.shape != (k_in,):
            raise ValueError(f"Expected col_rms shape ({k_in},), got {tuple(col_rms.shape)}")
        grid = tuple(candidate_maxes) if candidate_maxes is not None else DEFAULT_AW_CANDIDATE_MAXES
        h = col_rms.to(device=w_f32.device, dtype=torch.float32)
        h_sq = (h * h).clamp(min=1e-12)
        h_sq = h_sq / h_sq.mean().clamp(min=1e-12)
        weight_vec = h_sq.view(1, n_blocks, block_size)
    else:
        raise ValueError(f"Unknown NVFP4 mode: {mode!r}. Expected 'rtn', 'four_over_six', or 'aw_four_over_six'.")

    best_codes, best_s_fp8, best_w_hat = _quantize_blocks_for_max(w_blocks, block_amax, global_scale, grid[0])
    diff_sq = (w_blocks - best_w_hat).square()
    best_err = (diff_sq * weight_vec).sum(dim=-1) if weight_vec is not None else diff_sq.sum(dim=-1)
    chosen_non_six = torch.zeros((n_out, n_blocks), dtype=torch.bool, device=w_f32.device)

    for cand_max in grid[1:]:
        cand_codes, cand_s_fp8, cand_w_hat = _quantize_blocks_for_max(w_blocks, block_amax, global_scale, cand_max)
        c_diff_sq = (w_blocks - cand_w_hat).square()
        cand_err = (c_diff_sq * weight_vec).sum(dim=-1) if weight_vec is not None else c_diff_sq.sum(dim=-1)

        better = cand_err < best_err
        if better.any():
            better_3d = better.unsqueeze(-1)
            best_codes = torch.where(better_3d, cand_codes, best_codes)
            best_s_fp8 = torch.where(better, cand_s_fp8, best_s_fp8)
            best_w_hat = torch.where(better_3d, cand_w_hat, best_w_hat)
            best_err = torch.where(better, cand_err, best_err)
            chosen_non_six = chosen_non_six | better

    packed = pack_fp4_nibbles(best_codes.reshape(n_out, k_in))
    final_diff_sq = (w_blocks - best_w_hat).square()
    unweighted_mse = float(final_diff_sq.mean().item())
    weighted_mse = float((final_diff_sq * weight_vec).mean().item()) if weight_vec is not None else unweighted_mse
    frac_non_six = float(chosen_non_six.float().mean().item())

    return {
        "weight": packed,
        "weight_scale": best_s_fp8,
        "weight_scale_2": global_scale,
        "dequant_weight": best_w_hat.reshape(n_out, k_in),
        "stats": {
            "unweighted_mse": unweighted_mse,
            "weighted_mse": weighted_mse,
            "frac_non_six_blocks": frac_non_six,
        },
    }
