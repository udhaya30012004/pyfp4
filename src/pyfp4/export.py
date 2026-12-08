"""Model-agnostic ``modelopt`` NVFP4 checkpoint exporter & shard-streaming verifier.

Exports checkpoints natively compatible with SGLang (``--quantization modelopt_fp4``),
vLLM, and TensorRT-LLM, supporting Hugging Face Hub repo IDs, local directories, and
in-memory ``nn.Module`` objects.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from . import ops
from ._version import __version__

SKIP_COPY_SUFFIXES: tuple[str, ...] = (
    ".safetensors",
    ".bin",
    ".pt",
    ".pth",
    ".ckpt",
    ".msgpack",
    ".h5",
    ".ot",
)
SKIP_COPY_NAMES: frozenset[str] = frozenset(
    {
        "config.json",
        "hf_quant_config.json",
        "model.safetensors.index.json",
        "pytorch_model.bin.index.json",
    }
)


def build_hf_quant_config(
    exclude_modules: list[str],
    method: str,
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build ``hf_quant_config.json`` compatible with SGLang, vLLM, and TensorRT-LLM."""
    return {
        "producer": {
            "name": "modelopt",
            "version": f"0.48.0-pyfp4-{__version__}",
        },
        "quantization": {
            "quant_algo": "NVFP4",
            "kv_cache_quant_algo": None,
            "group_size": ops.FP4_BLOCK_SIZE,
            "exclude_modules": list(exclude_modules),
        },
        "pyfp4_provenance": {
            "pure_pytorch": True,
            "pyfp4_version": __version__,
            "method": method,
            **(provenance or {}),
        },
    }


def build_config_quantization_block(exclude_modules: list[str], method: str) -> dict[str, Any]:
    """Build ``quantization_config`` block for ``config.json``."""
    return {
        "config_groups": {
            "group_0": {
                "input_activations": {
                    "dynamic": False,
                    "num_bits": 4,
                    "type": "float",
                    "group_size": ops.FP4_BLOCK_SIZE,
                },
                "weights": {
                    "dynamic": False,
                    "num_bits": 4,
                    "type": "float",
                    "group_size": ops.FP4_BLOCK_SIZE,
                },
                "targets": ["Linear"],
            }
        },
        "ignore": list(exclude_modules),
        "quant_algo": "NVFP4",
        "group_size": ops.FP4_BLOCK_SIZE,
        "producer": {
            "name": "modelopt",
            "version": f"0.48.0-pyfp4-{__version__}",
        },
        "quant_method": "modelopt",
    }


def build_complete_exclude_modules(
    model: torch.nn.Module,
    quantized_names: Sequence[str],
    base_excludes: Sequence[str] = ("lm_head", "model.embed_tokens"),
) -> list[str]:
    """Ensure EVERY unquantized ``nn.Linear`` is explicitly listed in ``exclude_modules``."""
    qset = set(quantized_names)
    excludes: list[str] = []
    seen: set[str] = set()
    for name in base_excludes:
        if name not in seen:
            excludes.append(name)
            seen.add(name)
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and name not in qset and name not in seen:
            excludes.append(name)
            seen.add(name)
    return excludes


def is_lm_head_tied(model: torch.nn.Module, base_config: Mapping[str, Any]) -> bool:
    """Safely determine whether ``lm_head.weight`` is genuinely tied to ``embed_tokens.weight``."""
    if not bool(base_config.get("tie_word_embeddings", False)):
        return False
    sd = model.state_dict()
    if "lm_head.weight" not in sd:
        return True
    emb_key = "model.embed_tokens.weight" if "model.embed_tokens.weight" in sd else "embed_tokens.weight"
    if emb_key not in sd:
        return False
    return sd["lm_head.weight"].data_ptr() == sd[emb_key].data_ptr()


def assemble_export_state_dict(
    base_state_dict: Mapping[str, torch.Tensor],
    quantized_layers: Mapping[str, Mapping[str, torch.Tensor]],
    skip_tied_lm_head: bool = False,
    non_quant_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    """Assemble complete ``modelopt_fp4`` state_dict without dropping any bias, norm, or untied tensor."""
    export_tensors: dict[str, torch.Tensor] = {}

    for key, tensor in base_state_dict.items():
        if key == "lm_head.weight" and skip_tied_lm_head:
            continue

        if key.endswith(".weight"):
            mod_name = key[: -len(".weight")]
            if mod_name in quantized_layers:
                ql = quantized_layers[mod_name]
                export_tensors[f"{mod_name}.weight"] = ql["weight"].detach().contiguous().cpu()
                export_tensors[f"{mod_name}.weight_scale"] = ql["weight_scale"].detach().contiguous().cpu()
                export_tensors[f"{mod_name}.weight_scale_2"] = (
                    ql["weight_scale_2"].detach().to(torch.float32).reshape(()).contiguous().cpu().clone()
                )
                export_tensors[f"{mod_name}.input_scale"] = (
                    ql["input_scale"].detach().to(torch.float32).reshape(()).contiguous().cpu().clone()
                )
                continue

        t_cpu = tensor.detach().contiguous().cpu()
        if t_cpu.is_floating_point():
            t_cpu = t_cpu.to(non_quant_dtype)
        export_tensors[key] = t_cpu

    return export_tensors


def verify_export_tensors(
    export_tensors: Mapping[str, torch.Tensor],
    quantized_names: Sequence[str],
    sibling_groups: Sequence[Sequence[str]],
) -> dict[str, Any]:
    """Pre-save integrity gate verifying finiteness, NVFP4 dtypes/shapes, and fused sibling scale parity."""
    nan_inf_keys: list[str] = []
    for k, t in export_tensors.items():
        if t.dtype == torch.float8_e4m3fn or t.is_floating_point():
            if not torch.isfinite(t.to(torch.float32)).all():
                nan_inf_keys.append(k)
    assert not nan_inf_keys, f"Pre-save integrity failed: NaN/Inf in {nan_inf_keys[:5]}"

    for m in quantized_names:
        for suf in (".weight", ".weight_scale", ".weight_scale_2", ".input_scale"):
            assert f"{m}{suf}" in export_tensors, f"Missing NVFP4 tensor {m}{suf}"
        w = export_tensors[f"{m}.weight"]
        ws = export_tensors[f"{m}.weight_scale"]
        ws2 = export_tensors[f"{m}.weight_scale_2"]
        ins = export_tensors[f"{m}.input_scale"]
        assert w.dtype == torch.uint8 and w.ndim == 2, f"Bad weight dtype/shape on {m}: {w.dtype} {w.shape}"
        assert ws.dtype == torch.float8_e4m3fn and ws.ndim == 2, f"Bad weight_scale on {m}: {ws.dtype} {ws.shape}"
        assert ws.shape == (w.shape[0], (w.shape[1] * 2) // ops.FP4_BLOCK_SIZE), f"Scale/weight shape mismatch on {m}"
        assert ws2.dtype == torch.float32 and ws2.ndim == 0 and float(ws2.item()) > 0.0, f"Bad weight_scale_2 on {m}"
        assert ins.dtype == torch.float32 and ins.ndim == 0 and float(ins.item()) > 0.0, f"Bad input_scale on {m}"

    qset = set(quantized_names)
    checked_groups = 0
    for grp in sibling_groups:
        present = [m for m in grp if m in qset]
        if len(present) < 2:
            continue
        ref_ws2 = float(export_tensors[f"{present[0]}.weight_scale_2"].item())
        ref_ins = float(export_tensors[f"{present[0]}.input_scale"].item())
        for m in present[1:]:
            cur_ws2 = float(export_tensors[f"{m}.weight_scale_2"].item())
            cur_ins = float(export_tensors[f"{m}.input_scale"].item())
            assert cur_ws2 == ref_ws2, f"Fused sibling weight_scale_2 mismatch: {present[0]}={ref_ws2} vs {m}={cur_ws2}"
            assert cur_ins == ref_ins, f"Fused sibling input_scale mismatch: {present[0]}={ref_ins} vs {m}={cur_ins}"
        checked_groups += 1

    return {
        "total_tensors": len(export_tensors),
        "quantized_linears": len(quantized_names),
        "fused_sibling_groups_verified": checked_groups,
        "nan_inf_count": 0,
    }


def save_sharded_safetensors(
    export_tensors: Mapping[str, torch.Tensor],
    out_dir: Path,
    max_shard_bytes: int = 4_000_000_000,
) -> tuple[list[str], int]:
    """Save ``export_tensors`` as single ``model.safetensors`` or sharded safetensors + index."""
    from safetensors.torch import save_file

    for stale in out_dir.glob("model*.safetensors*"):
        stale.unlink()

    total_payload = sum(t.numel() * t.element_size() for t in export_tensors.values())
    if total_payload <= max_shard_bytes:
        out_file = out_dir / "model.safetensors"
        save_file(dict(export_tensors), str(out_file), metadata={"format": "pt"})
        return [out_file.name], out_file.stat().st_size

    shards: list[dict[str, torch.Tensor]] = []
    cur_shard: dict[str, torch.Tensor] = {}
    cur_bytes = 0
    for k, t in export_tensors.items():
        t_bytes = t.numel() * t.element_size()
        if cur_shard and (cur_bytes + t_bytes > max_shard_bytes):
            shards.append(cur_shard)
            cur_shard = {}
            cur_bytes = 0
        cur_shard[k] = t
        cur_bytes += t_bytes
    if cur_shard:
        shards.append(cur_shard)

    n_shards = len(shards)
    weight_map: dict[str, str] = {}
    shard_files: list[str] = []
    disk_bytes = 0
    for idx, shard_dict in enumerate(shards, 1):
        fname = f"model-{idx:05d}-of-{n_shards:05d}.safetensors"
        fpath = out_dir / fname
        save_file(shard_dict, str(fpath), metadata={"format": "pt"})
        disk_bytes += fpath.stat().st_size
        shard_files.append(fname)
        for k in shard_dict:
            weight_map[k] = fname

    index_payload = {
        "metadata": {"total_size": total_payload},
        "weight_map": weight_map,
    }
    (out_dir / "model.safetensors.index.json").write_text(json.dumps(index_payload, indent=2), encoding="utf-8")
    return shard_files, disk_bytes


def export_nvfp4_checkpoint(
    out_dir: Path,
    base_config: Mapping[str, Any],
    base_state_dict: Mapping[str, torch.Tensor],
    quantized_layers: Mapping[str, Mapping[str, torch.Tensor]],
    exclude_modules: list[str],
    sibling_groups: Sequence[Sequence[str]],
    method: str,
    provenance: dict[str, Any] | None = None,
    base_dir: Path | None = None,
    tokenizer: Any | None = None,
    generation_config: Any | None = None,
    skip_tied_lm_head: bool = False,
    max_shard_bytes: int = 4_000_000_000,
    non_quant_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, Any]:
    """Full verified export of a ``modelopt`` NVFP4 checkpoint to ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    quantized_names = sorted(quantized_layers.keys())

    export_tensors = assemble_export_state_dict(
        base_state_dict=base_state_dict,
        quantized_layers=quantized_layers,
        skip_tied_lm_head=skip_tied_lm_head,
        non_quant_dtype=non_quant_dtype,
    )
    integrity = verify_export_tensors(export_tensors, quantized_names, sibling_groups)
    shard_files, st_bytes = save_sharded_safetensors(export_tensors, out_dir, max_shard_bytes=max_shard_bytes)

    hf_qcfg = build_hf_quant_config(exclude_modules, method, provenance=provenance)
    (out_dir / "hf_quant_config.json").write_text(json.dumps(hf_qcfg, indent=2), encoding="utf-8")

    out_cfg = dict(base_config)
    out_cfg["quantization_config"] = build_config_quantization_block(exclude_modules, method)
    if "torch_dtype" not in out_cfg:
        out_cfg["torch_dtype"] = str(non_quant_dtype).replace("torch.", "")
    (out_dir / "config.json").write_text(json.dumps(out_cfg, indent=2), encoding="utf-8")

    copied_meta: list[str] = []
    # 1. Copy extra local metadata files if source was a local directory (preserves exact tokenizer & chat_template)
    if base_dir is not None and base_dir.exists():
        for item in base_dir.iterdir():
            if not item.is_file():
                continue
            if item.name.startswith(".") or item.name in SKIP_COPY_NAMES:
                continue
            if item.name.endswith(SKIP_COPY_SUFFIXES):
                continue
            shutil.copy2(item, out_dir / item.name)
            copied_meta.append(item.name)

    # 2. Save tokenizer ONLY if not already copied verbatim from base_dir (prevents re-serialization drift)
    has_copied_tok = (out_dir / "tokenizer_config.json").exists() or (out_dir / "tokenizer.json").exists()
    if tokenizer is not None and hasattr(tokenizer, "save_pretrained") and not has_copied_tok:
        saved = tokenizer.save_pretrained(str(out_dir))
        if isinstance(saved, (list, tuple)):
            for p in saved:
                name = Path(p).name
                if name not in copied_meta:
                    copied_meta.append(name)

    # 3. Save generation_config.json if available and not already copied
    if generation_config is not None and hasattr(generation_config, "save_pretrained"):
        if not (out_dir / "generation_config.json").exists():
            generation_config.save_pretrained(str(out_dir))
            copied_meta.append("generation_config.json")

    return {
        "output_dir": str(out_dir),
        "shard_files": shard_files,
        "safetensors_bytes": st_bytes,
        "excluded_modules": list(exclude_modules),
        "copied_meta_files": sorted(set(copied_meta)),
        "integrity": integrity,
    }


def verify_checkpoint_dir(checkpoint_dir: str | Path) -> dict[str, Any]:
    """Memory-safe, shard-streaming on-disk verifier for an exported NVFP4 checkpoint."""
    from safetensors import safe_open

    cdir = Path(checkpoint_dir)
    if not cdir.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {cdir}")

    hf_qcfg_path = cdir / "hf_quant_config.json"
    cfg_path = cdir / "config.json"
    if not hf_qcfg_path.exists():
        raise FileNotFoundError(f"Missing hf_quant_config.json in {cdir}")
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing config.json in {cdir}")

    hf_qcfg = json.loads(hf_qcfg_path.read_text(encoding="utf-8"))
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    q_block = hf_qcfg.get("quantization", {})
    assert q_block.get("quant_algo") == "NVFP4", f"Expected quant_algo='NVFP4', got {q_block.get('quant_algo')!r}"
    assert int(q_block.get("group_size", -1)) == ops.FP4_BLOCK_SIZE, f"Expected group_size=16, got {q_block.get('group_size')}"
    cfg_q = cfg.get("quantization_config", {})
    assert cfg_q.get("quant_method") == "modelopt", f"Expected quant_method='modelopt', got {cfg_q.get('quant_method')!r}"

    index_path = cdir / "model.safetensors.index.json"
    single_path = cdir / "model.safetensors"
    if index_path.exists():
        idx_data = json.loads(index_path.read_text(encoding="utf-8"))
        shard_names = sorted(set(idx_data["weight_map"].values()))
    elif single_path.exists():
        shard_names = ["model.safetensors"]
    else:
        raise FileNotFoundError(f"No model.safetensors or model.safetensors.index.json found in {cdir}")

    # Stream shard-by-shard so even 70B checkpoints verify in minimal RAM
    total_tensors = 0
    nan_inf_keys: list[str] = []
    weight_shapes: dict[str, tuple[tuple[int, ...], torch.dtype]] = {}
    scale_shapes: dict[str, tuple[tuple[int, ...], torch.dtype]] = {}
    ws2_vals: dict[str, float] = {}
    ins_vals: dict[str, float] = {}

    for sname in shard_names:
        spath = cdir / sname
        if not spath.exists():
            raise FileNotFoundError(f"Missing shard file listed in index: {spath}")
        with safe_open(str(spath), framework="pt", device="cpu") as f:
            for k in f.keys():
                t = f.get_tensor(k)
                total_tensors += 1
                if t.dtype == torch.float8_e4m3fn or t.is_floating_point():
                    if not torch.isfinite(t.to(torch.float32)).all():
                        nan_inf_keys.append(k)
                if k.endswith(".weight_scale_2"):
                    mod = k[: -len(".weight_scale_2")]
                    assert t.dtype == torch.float32 and t.ndim == 0, f"Bad weight_scale_2 on {mod}"
                    val = float(t.item())
                    assert val > 0.0, f"Non-positive weight_scale_2 on {mod}: {val}"
                    ws2_vals[mod] = val
                elif k.endswith(".input_scale"):
                    mod = k[: -len(".input_scale")]
                    assert t.dtype == torch.float32 and t.ndim == 0, f"Bad input_scale on {mod}"
                    val = float(t.item())
                    assert val > 0.0, f"Non-positive input_scale on {mod}: {val}"
                    ins_vals[mod] = val
                elif k.endswith(".weight_scale"):
                    mod = k[: -len(".weight_scale")]
                    scale_shapes[mod] = (tuple(t.shape), t.dtype)
                elif k.endswith(".weight"):
                    mod = k[: -len(".weight")]
                    weight_shapes[mod] = (tuple(t.shape), t.dtype)

    assert not nan_inf_keys, f"Found NaN/Inf in tensors: {nan_inf_keys[:5]}"

    quantized_names = sorted(scale_shapes.keys())
    assert len(quantized_names) > 0, "Checkpoint contains 0 NVFP4-quantized layers!"

    exclude_set = set(q_block.get("exclude_modules", []))
    for m in quantized_names:
        assert m not in exclude_set, f"Module {m} is in exclude_modules but has NVFP4 weight_scale!"
        assert m in weight_shapes, f"Missing {m}.weight"
        assert m in ws2_vals, f"Missing {m}.weight_scale_2"
        assert m in ins_vals, f"Missing {m}.input_scale"
        w_shape, w_dtype = weight_shapes[m]
        s_shape, s_dtype = scale_shapes[m]
        assert w_dtype == torch.uint8 and len(w_shape) == 2, f"Bad {m}.weight: {w_dtype} {w_shape}"
        assert s_dtype == torch.float8_e4m3fn and len(s_shape) == 2, f"Bad {m}.weight_scale: {s_dtype} {s_shape}"
        assert s_shape == (w_shape[0], (w_shape[1] * 2) // ops.FP4_BLOCK_SIZE), f"Shape mismatch on {m}: {w_shape} vs {s_shape}"

    sibling_groups = ops.discover_fused_sibling_groups(quantized_names)
    checked_groups = 0
    for grp in sibling_groups:
        ref_ws2 = ws2_vals[grp[0]]
        ref_ins = ins_vals[grp[0]]
        for m in grp[1:]:
            assert ws2_vals[m] == ref_ws2, f"Fused sibling weight_scale_2 mismatch: {grp[0]}={ref_ws2} vs {m}={ws2_vals[m]}"
            assert ins_vals[m] == ref_ins, f"Fused sibling input_scale mismatch: {grp[0]}={ref_ins} vs {m}={ins_vals[m]}"
        checked_groups += 1

    return {
        "valid": True,
        "checkpoint_dir": str(cdir),
        "shard_count": len(shard_names),
        "total_tensors": total_tensors,
        "quantized_linears": len(quantized_names),
        "excluded_modules_count": len(exclude_set),
        "fused_sibling_groups_verified": checked_groups,
        "nan_inf_count": 0,
        "producer": hf_qcfg.get("producer", {}),
    }
