"""Unit tests for ``pyfp4.smooth``."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn

from pyfp4 import smooth


def test_gemma_rmsnorm_and_bias_folding_identity() -> None:
    class _GemmaRMSNorm(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(dim) * 0.1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            return x * rms * (1.0 + self.weight)

    norm = _GemmaRMSNorm(32)
    lin = nn.Linear(32, 32, bias=True)
    x = torch.randn(4, 32)
    y_before = lin(norm(x))
    s = torch.linspace(0.5, 2.5, 32)
    smooth._fold_norm_divide(norm, s, is_gemma=True)
    smooth._fold_linear_in_multiply([lin], s)
    y_after = lin(norm(x))
    assert (y_before - y_after).abs().max().item() < 1e-5


def test_swiglu_up_down_bias_folding_identity() -> None:
    x = torch.randn(4, 32)
    gate = nn.Linear(32, 64, bias=False)
    up = nn.Linear(32, 64, bias=True)
    down = nn.Linear(64, 32, bias=False)
    y_b = down(torch.nn.functional.silu(gate(x)) * up(x))
    s_d = torch.linspace(1.0, 4.0, 64)
    smooth._fold_up_down_pair(up, down, s_d)
    y_a = down(torch.nn.functional.silu(gate(x)) * up(x))
    assert (y_b - y_a).abs().max().item() < 1e-5
