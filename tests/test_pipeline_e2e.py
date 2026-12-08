"""End-to-end tests for ``pyfp4.quantize`` and ``pyfp4.verify_checkpoint`` on a synthetic CausalLM."""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
import torch.nn as nn

import pyfp4


class _ToyBlock(nn.Module):
    def __init__(self, d: int = 32, inter: int = 64):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(d)
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(d, d, bias=False)
        self.self_attn.k_proj = nn.Linear(d, d, bias=False)
        self.self_attn.v_proj = nn.Linear(d, d, bias=False)
        self.self_attn.o_proj = nn.Linear(d, d, bias=False)
        self.post_attention_layernorm = nn.LayerNorm(d)
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(d, inter, bias=False)
        self.mlp.up_proj = nn.Linear(d, inter, bias=False)
        self.mlp.down_proj = nn.Linear(inter, d, bias=False)

    def forward(self, hidden_states: torch.Tensor, **_kw):
        h = self.input_layernorm(hidden_states)
        q, k, v = self.self_attn.q_proj(h), self.self_attn.k_proj(h), self.self_attn.v_proj(h)
        attn = torch.softmax((q @ k.transpose(-1, -2)) / (q.shape[-1] ** 0.5), dim=-1) @ v
        x = hidden_states + self.self_attn.o_proj(attn)
        m = self.post_attention_layernorm(x)
        x = x + self.mlp.down_proj(torch.nn.functional.silu(self.mlp.gate_proj(m)) * self.mlp.up_proj(m))
        return (x,)


class _ToyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(64, 32)
        self.model.layers = nn.ModuleList([_ToyBlock(32, 64), _ToyBlock(32, 64)])
        self.model.norm = nn.LayerNorm(32)
        self.lm_head = nn.Linear(32, 64, bias=False)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
        h = self.model.embed_tokens(input_ids)
        for lyr in self.model.layers:
            h = lyr(h)[0]
        return self.lm_head(self.model.norm(h))


@pytest.mark.parametrize("method", ["rtn", "aw_4o6", "gptq"])
def test_e2e_quantize_and_verify(tmp_path: Path, method: str) -> None:
    torch.manual_seed(42)
    model = _ToyLM().to(torch.bfloat16)
    cal_ids = torch.randint(0, 64, (4, 16), dtype=torch.long)
    out_dir = tmp_path / f"toy_{method}"

    res = pyfp4.quantize(
        model,
        out_dir,
        calibration=cal_ids,
        method=method,
        n_calib_samples=4,
        seq_len=16,
        batch_size=2,
        protect_outliers=False,
        verbose=False,
    )
    assert res.quantized_linears == 14
    assert res.integrity["nan_inf_count"] == 0

    report = pyfp4.verify_checkpoint(out_dir)
    assert report["valid"] is True
    assert report["quantized_linears"] == 14
    assert report["fused_sibling_groups_verified"] == 4


def test_e2e_aw4o6_with_smooth_and_fp16_export(tmp_path: Path) -> None:
    from safetensors import safe_open

    torch.manual_seed(7)
    model = _ToyLM().to(torch.float16)
    cal_ids = torch.randint(0, 64, (4, 16), dtype=torch.long)
    out_dir = tmp_path / "toy_fp16_smooth_aw"
    cfg = pyfp4.NVFP4Config(
        method="aw_4o6",
        smooth=True,
        protect_outliers=False,
        torch_dtype="float16",
        n_calib_samples=4,
        seq_len=16,
        batch_size=2,
    )
    res = pyfp4.quantize(model, out_dir, config=cfg, calibration=cal_ids, verbose=False)
    assert res.quantized_linears == 14
    report = pyfp4.verify_checkpoint(out_dir)
    assert report["valid"] is True
    # Confirm non-quantized weights stayed float16 (not overwritten to bfloat16!)
    with safe_open(str(out_dir / "model.safetensors"), framework="pt", device="cpu") as f:
        assert f.get_tensor("model.embed_tokens.weight").dtype == torch.float16

