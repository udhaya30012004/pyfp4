"""Unit tests for ``pyfp4.ops``."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from pyfp4 import ops


def test_e2m1_rne_tie_breaking() -> None:
    test_vals = torch.tensor(
        [0.0, 0.25, 0.26, 0.74, 0.75, 1.25, 1.26, 1.74, 1.75, 2.50, 2.51, 3.49, 3.50, 5.00, 5.01, 99.0],
        dtype=torch.float32,
    )
    expected_pos = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7], dtype=torch.uint8)
    assert torch.equal(ops.quantize_to_fp4_e2m1_codes(test_vals), expected_pos)
    assert torch.equal(ops.quantize_to_fp4_e2m1_codes(-test_vals), expected_pos | 8)


def test_nibble_pack_unpack_roundtrip() -> None:
    rng = torch.Generator().manual_seed(42)
    codes = torch.randint(0, 16, (64, 128), generator=rng, dtype=torch.uint8)
    packed = ops.pack_fp4_nibbles(codes)
    assert packed.shape == (64, 64) and packed.dtype == torch.uint8
    assert torch.equal(ops.unpack_fp4_nibbles(packed), codes)


def test_4o6_and_aw_4o6_beat_rtn() -> None:
    rng = torch.Generator().manual_seed(42)
    W = torch.randn(256, 512, generator=rng, dtype=torch.float32) * 0.04
    col_rms = torch.exp(torch.randn(512, generator=rng) * 0.8)
    out_rtn = ops.quantize_weight_nvfp4(W, mode="rtn")
    out_4o6 = ops.quantize_weight_nvfp4(W, mode="four_over_six")
    out_aw = ops.quantize_weight_nvfp4(W, mode="aw_four_over_six", col_rms=col_rms)
    assert out_4o6["stats"]["unweighted_mse"] <= out_rtn["stats"]["unweighted_mse"]

    w_hat_rtn = ops.dequantize_nvfp4_weight(out_rtn["weight"], out_rtn["weight_scale"], out_rtn["weight_scale_2"])
    h_sq = (col_rms * col_rms) / (col_rms * col_rms).mean()
    rtn_wmse = float(((W - w_hat_rtn).square() * h_sq.unsqueeze(0)).mean().item())
    assert out_aw["stats"]["weighted_mse"] <= rtn_wmse


def test_edge_cases_zero_underflow_noncontiguous() -> None:
    rng = torch.Generator().manual_seed(42)
    W_edge = torch.randn(32, 64, generator=rng, dtype=torch.float32) * 0.02
    W_edge[0, :16] = 0.0
    W_edge[1, :16] = 1e-12
    W_edge[2, 0] = 5.0
    W_nc = W_edge.T.contiguous().T
    for mode in ("rtn", "four_over_six", "aw_four_over_six"):
        out_e = ops.quantize_weight_nvfp4(W_nc, mode=mode, col_rms=torch.ones(64))
        w_hat_e = ops.dequantize_nvfp4_weight(out_e["weight"], out_e["weight_scale"], out_e["weight_scale_2"])
        assert torch.isfinite(w_hat_e).all()


def test_fused_sibling_discovery_dense_moe_mixtral() -> None:
    sample_names = [
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.k_proj",
        "model.layers.0.self_attn.v_proj",
        "model.layers.0.self_attn.o_proj",
        "model.layers.0.mlp.experts.0.gate_proj",
        "model.layers.0.mlp.experts.0.up_proj",
        "model.layers.0.mlp.experts.0.down_proj",
        "model.layers.1.block_sparse_mlp.experts.2.w1",
        "model.layers.1.block_sparse_mlp.experts.2.w3",
    ]
    groups = ops.discover_fused_sibling_groups(sample_names)
    assert len(groups) == 3


def test_hybrid_input_scale_and_w4a4_fake_quant() -> None:
    normal_stat = {"absmax": 10.0, "token_p9999": 3.0, "outlier_ratio": 15.0}
    outlier_stat = {"absmax": 750.0, "token_p9999": 200.0, "outlier_ratio": 5000.0}
    assert ops.select_safe_input_amax(normal_stat, "hybrid") == 10.0
    assert ops.select_safe_input_amax(outlier_stat, "hybrid") == 375.0

    rng = torch.Generator().manual_seed(42)
    x_act = torch.randn(4, 32, generator=rng) * 2.0
    in_s = ops.compute_input_scale(float(x_act.abs().max().item()))
    x_hat = ops.quantize_nvfp4_activation_fake(x_act, in_s)
    assert x_hat.shape == x_act.shape and torch.isfinite(x_hat).all()


def test_hessian_weighted_4o6_block_selector() -> None:
    rng = torch.Generator().manual_seed(42)
    W = torch.randn(32, 16, generator=rng, dtype=torch.float32) * 0.04
    gs = (W.abs().max() / (ops.FP4_E2M1_MAX * ops.FP8_E4M3_MAX)).clamp(min=1e-12)
    h_diag = torch.linspace(0.1, 10.0, 16)
    _, _, w_hat_h, _ = ops.select_best_block_scale_4o6(W, gs, ops.DEFAULT_GPTQ_CANDIDATE_MAXES, col_weights=h_diag)
    _, _, w_hat_6, _ = ops.select_best_block_scale_4o6(W, gs, (6.0,), col_weights=h_diag)
    err_h = ((W - w_hat_h).square() * h_diag.unsqueeze(0)).sum().item()
    err_6 = ((W - w_hat_6).square() * h_diag.unsqueeze(0)).sum().item()
    assert err_h <= err_6 + 1e-9
