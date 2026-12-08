"""Unit tests for ``pyfp4.calibrate``."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn

from pyfp4 import calibrate as ch


def test_dynamic_top_k_scaling() -> None:
    assert ch.compute_dynamic_top_k(1_048_576) == 4096
    assert ch.compute_dynamic_top_k(5_000_000) >= 10_064
    assert ch.compute_dynamic_top_k(100_000_000) == 65536


def test_target_filtering_and_outlier_selection() -> None:
    class _ToyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(64, 32)
            self.q_proj = nn.Linear(32, 32, bias=True)
            self.odd_proj = nn.Linear(30, 32)
            self.gate = nn.Linear(32, 8, bias=False)
            self.visual = nn.Module()
            self.visual.proj = nn.Linear(32, 32)
            self.mlp = nn.Module()
            self.mlp.down_proj = nn.Linear(64, 32)
            self.lm_head = nn.Linear(32, 64, bias=False)

        def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
            h = self.embed_tokens(input_ids)
            h = self.q_proj(h)
            up = torch.cat([h, h], dim=-1)
            up[:, 0, 0] = 500.0
            h = self.mlp.down_proj(up)
            return self.lm_head(h)

    toy = _ToyModel()
    targets = ch.get_target_linear_names(toy)
    assert targets == ["q_proj", "mlp.down_proj"]

    cal_ids = torch.randint(0, 64, (4, 16), dtype=torch.long)
    stats = ch.collect_activation_stats(toy, cal_ids, batch_size=2, verbose=False)
    assert stats["schema_version"] == 2
    assert abs(stats["layers"]["mlp.down_proj"]["col_absmax"][0].item() - 500.0) < 1e-4

    selected = ch.select_outlier_layers(stats, top_k=1, min_outlier_ratio=10.0)
    assert selected == ["mlp.down_proj"]
