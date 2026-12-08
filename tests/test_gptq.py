"""Unit tests for ``pyfp4.gptq``."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn

from pyfp4 import calibrate as ch
from pyfp4 import gptq, ops


def test_fp64_cholesky_ill_conditioned_and_monotonic_mse() -> None:
    rng = torch.Generator().manual_seed(42)
    W = torch.randn(64, 128, generator=rng, dtype=torch.float32) * 0.04
    X = torch.randn(512, 128, generator=rng, dtype=torch.float64)
    scales = torch.logspace(-2.5, 2.5, 128, dtype=torch.float64)
    X = X * scales.unsqueeze(0)
    H = (2.0 / X.shape[0]) * (X.T @ X)

    q_gptq = gptq.quantize_weight_gptq_nvfp4(W, H, damp_pct=0.05)
    col_rms = torch.sqrt((torch.diag(H) * 0.5).clamp(min=1e-12)).to(torch.float32)
    q_aw = ops.quantize_weight_nvfp4(W, mode="aw_four_over_six", col_rms=col_rms)
    q_rtn = ops.quantize_weight_nvfp4(W, mode="rtn")

    H32 = H.to(torch.float32)
    h_tr = float(torch.diag(H).sum().item())
    hmse_aw = float((((W - q_aw["dequant_weight"]) @ H32) * (W - q_aw["dequant_weight"])).sum().item() / (64 * h_tr))
    hmse_rtn = float((((W - q_rtn["dequant_weight"]) @ H32) * (W - q_rtn["dequant_weight"])).sum().item() / (64 * h_tr))
    assert q_gptq["stats"]["hessian_out_mse"] <= hmse_aw + 1e-12
    assert hmse_aw <= hmse_rtn + 1e-12


def test_catcher_and_4stage_sequential_gptq() -> None:
    class _ToyLayer(nn.Module):
        def __init__(self, d: int = 32, inter: int = 64):
            super().__init__()
            self.input_layernorm = nn.LayerNorm(d)
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(d, d, bias=True)
            self.self_attn.k_proj = nn.Linear(d, d, bias=True)
            self.self_attn.v_proj = nn.Linear(d, d, bias=True)
            self.self_attn.o_proj = nn.Linear(d, d, bias=False)
            self.post_attention_layernorm = nn.LayerNorm(d)
            self.mlp = nn.Module()
            self.mlp.gate_proj = nn.Linear(d, inter, bias=False)
            self.mlp.up_proj = nn.Linear(d, inter, bias=True)
            self.mlp.down_proj = nn.Linear(inter, d, bias=False)

        def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None, **_kw):
            h = self.input_layernorm(hidden_states)
            q, k, v = self.self_attn.q_proj(h), self.self_attn.k_proj(h), self.self_attn.v_proj(h)
            scores = (q @ k.transpose(-1, -2)) / (q.shape[-1] ** 0.5)
            if attention_mask is not None:
                scores = scores + attention_mask
            attn_out = torch.softmax(scores, dim=-1) @ v
            x = hidden_states + self.self_attn.o_proj(attn_out)
            m = self.post_attention_layernorm(x)
            x = x + self.mlp.down_proj(torch.nn.functional.silu(self.mlp.gate_proj(m)) * self.mlp.up_proj(m))
            return (x,)

    class _ToyCausalLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(64, 32)
            self.model.layers = nn.ModuleList([_ToyLayer(32, 64), _ToyLayer(32, 64)])
            self.model.norm = nn.LayerNorm(32)
            self.lm_head = nn.Linear(32, 64, bias=False)

        def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
            b, s = input_ids.shape
            h = self.model.embed_tokens(input_ids)
            mask = torch.triu(
                torch.full((s, s), float("-inf"), device=h.device, dtype=h.dtype),
                diagonal=1,
            ).unsqueeze(0).expand(b, -1, -1)
            for lyr in self.model.layers:
                h = lyr(h, attention_mask=mask)[0]
            return self.lm_head(self.model.norm(h))

    toy = _ToyCausalLM().to(torch.bfloat16)
    cal = torch.randint(0, 64, (4, 16), dtype=torch.long)
    qnames = ch.get_target_linear_names(toy)
    groups = ops.discover_fused_sibling_groups(qnames)
    qlayers, metrics = gptq.run_sequential_gptq_model(toy, cal, qnames, groups, batch_size=2, verbose=False)
    assert metrics["quantized_linears"] == len(qnames) == 14
    for grp in groups:
        ws2_0 = float(qlayers[grp[0]]["weight_scale_2"].item())
        ins_0 = float(qlayers[grp[0]]["input_scale"].item())
        for m in grp[1:]:
            assert float(qlayers[m]["weight_scale_2"].item()) == ws2_0
            assert float(qlayers[m]["input_scale"].item()) == ins_0
