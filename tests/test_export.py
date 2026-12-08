"""Unit tests for ``pyfp4.export`` and shard-streaming ``verify_checkpoint_dir``."""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from pyfp4 import export as exp
from pyfp4 import ops


def test_export_hybrid_arch_and_sharded_verify(tmp_path: Path) -> None:
    def _make_fake_quant(w: torch.Tensor, gs: torch.Tensor | None = None, ins: float = 0.01):
        q = ops.quantize_weight_nvfp4(w, mode="rtn", global_scale_override=gs)
        return {
            "weight": q["weight"],
            "weight_scale": q["weight_scale"],
            "weight_scale_2": q["weight_scale_2"],
            "input_scale": torch.tensor(ins, dtype=torch.float32),
        }

    sd = {
        "model.embed_tokens.weight": torch.randn(64, 32, dtype=torch.bfloat16),
        "model.layers.0.input_layernorm.weight": torch.ones(32, dtype=torch.bfloat16),
        "model.layers.0.self_attn.q_proj.weight": torch.randn(32, 32, dtype=torch.bfloat16),
        "model.layers.0.self_attn.q_proj.bias": torch.randn(32, dtype=torch.bfloat16),
        "model.layers.0.self_attn.k_proj.weight": torch.randn(16, 32, dtype=torch.bfloat16),
        "model.layers.0.self_attn.k_proj.bias": torch.randn(16, dtype=torch.bfloat16),
        "model.layers.0.self_attn.v_proj.weight": torch.randn(16, 32, dtype=torch.bfloat16),
        "model.layers.0.self_attn.v_proj.bias": torch.randn(16, dtype=torch.bfloat16),
        "model.layers.0.self_attn.q_norm.weight": torch.ones(16, dtype=torch.bfloat16),
        "model.layers.0.self_attn.k_norm.weight": torch.ones(16, dtype=torch.bfloat16),
        "model.layers.0.self_attn.o_proj.weight": torch.randn(32, 32, dtype=torch.bfloat16),
        "model.layers.0.pre_feedforward_layernorm.weight": torch.ones(32, dtype=torch.bfloat16),
        "model.layers.0.post_feedforward_layernorm.weight": torch.ones(32, dtype=torch.bfloat16),
        "model.layers.0.mlp.gate_proj.weight": torch.randn(64, 32, dtype=torch.bfloat16),
        "model.layers.0.mlp.up_proj.weight": torch.randn(64, 32, dtype=torch.bfloat16),
        "model.layers.0.mlp.down_proj.weight": torch.randn(32, 64, dtype=torch.bfloat16),
        "model.norm.weight": torch.ones(32, dtype=torch.bfloat16),
        "lm_head.weight": torch.randn(64, 32, dtype=torch.bfloat16),
    }
    qnames = [
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.k_proj",
        "model.layers.0.self_attn.v_proj",
        "model.layers.0.self_attn.o_proj",
        "model.layers.0.mlp.gate_proj",
        "model.layers.0.mlp.up_proj",
    ]
    groups = ops.discover_fused_sibling_groups(qnames)
    shared_ws2 = ops.compute_shared_weight_scale_2({m: sd[f"{m}.weight"] for m in qnames}, groups)
    qlayers = {m: _make_fake_quant(sd[f"{m}.weight"], gs=shared_ws2.get(m), ins=0.01) for m in qnames}

    assembled = exp.assemble_export_state_dict(sd, qlayers, skip_tied_lm_head=False)
    for must_keep in (
        "lm_head.weight",
        "model.layers.0.self_attn.q_proj.bias",
        "model.layers.0.self_attn.q_norm.weight",
        "model.layers.0.pre_feedforward_layernorm.weight",
        "model.layers.0.mlp.down_proj.weight",
    ):
        assert must_keep in assembled and assembled[must_keep].dtype == torch.bfloat16

    base_dir = tmp_path / "base"
    out_dir = tmp_path / "out"
    base_dir.mkdir()
    (base_dir / "merges.txt").write_text("dummy", encoding="utf-8")
    (base_dir / "vocab.json").write_text("{}", encoding="utf-8")

    res = exp.export_nvfp4_checkpoint(
        out_dir=out_dir,
        base_dir=base_dir,
        base_config={"tie_word_embeddings": True, "num_hidden_layers": 1},
        base_state_dict=sd,
        quantized_layers=qlayers,
        exclude_modules=["lm_head", "model.embed_tokens", "model.layers.0.mlp.down_proj"],
        sibling_groups=groups,
        method="gptq",
        skip_tied_lm_head=True,
        max_shard_bytes=4096,
    )
    assert len(res["shard_files"]) >= 2
    assert (out_dir / "model.safetensors.index.json").exists()
    assert (out_dir / "merges.txt").exists() and (out_dir / "vocab.json").exists()

    # Verify shard-streaming on-disk verifier!
    v_report = exp.verify_checkpoint_dir(out_dir)
    assert v_report["valid"] is True
    assert v_report["shard_count"] >= 2
    assert v_report["quantized_linears"] == 6
    assert v_report["fused_sibling_groups_verified"] == 2
    assert v_report["nan_inf_count"] == 0
