"""Pure-PyTorch single-pass activation calibration via forward pre-hooks."""

from __future__ import annotations

import logging
import math
import time
from typing import Any, Iterable

import torch
import torch.nn as nn

from .config import DEFAULT_EXCLUDE_MODULES, DEFAULT_EXCLUDE_PREFIXES

logger = logging.getLogger("pyfp4.calibrate")

FP4_ALIGNMENT: int = 16


def _is_moe_router(name: str, module: nn.Linear) -> bool:
    """Detect MoE router linear gates (e.g. ``*.mlp.gate``, ``*.block_sparse_mlp.gate``, ``*.router``)."""
    leaf = name.rsplit(".", 1)[-1]
    if leaf in ("router", "shared_expert_gate"):
        return True
    if leaf == "gate" and module.out_features <= 512:
        return True
    return False


def get_target_linear_names(
    model: nn.Module,
    exclude_modules: Iterable[str] = DEFAULT_EXCLUDE_MODULES,
    exclude_prefixes: Iterable[str] = DEFAULT_EXCLUDE_PREFIXES,
    require_fp4_alignment: bool = True,
) -> list[str]:
    """Return ordered list of all NVFP4-eligible ``nn.Linear`` module names."""
    excluded = set(exclude_modules)
    prefixes = tuple(exclude_prefixes)
    names: list[str] = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if name in excluded:
            continue
        if prefixes and name.startswith(prefixes):
            continue
        if _is_moe_router(name, module):
            continue
        if require_fp4_alignment and (
            module.in_features % FP4_ALIGNMENT != 0 or module.out_features % FP4_ALIGNMENT != 0
        ):
            continue
        names.append(name)
    return names


def compute_dynamic_top_k(total_tokens: int, min_k: int = 4096, max_k: int = 65536) -> int:
    """Size the streaming top-K token-max buffer so p99.9 / p99.99 / p99.999 are exact."""
    needed = int(math.ceil(0.002 * max(total_tokens, 1))) + 64
    return max(min_k, min(needed, max_k))


def select_outlier_layers(
    act_stats: dict[str, Any],
    top_k: int | None = None,
    top_k_pct: float = 0.14,
    min_outlier_ratio: float = 200.0,
    name_suffixes: tuple[str, ...] = (".mlp.down_proj", ".down_proj", ".w2"),
) -> list[str]:
    """Dynamically select the highest activation-outlier layers to keep in BF16."""
    layers = act_stats.get("layers", {})
    candidates: list[tuple[str, float]] = []
    for lname, st in layers.items():
        if name_suffixes and not any(lname.endswith(suf) for suf in name_suffixes):
            continue
        ratio = float(st.get("outlier_ratio", 0.0))
        candidates.append((lname, ratio))

    if not candidates:
        return []

    candidates.sort(key=lambda x: x[1], reverse=True)
    k = max(1, int(round(top_k_pct * len(candidates)))) if top_k is None else max(0, int(top_k))
    if k == 0:
        return []

    return [lname for lname, ratio in candidates[:k] if ratio >= min_outlier_ratio]


class _LayerStatsAccumulator:
    """Streaming exact activation statistics accumulator for one ``nn.Linear`` layer."""

    def __init__(self, in_features: int, top_k: int = 4096) -> None:
        self.in_features = in_features
        self.top_k = top_k
        self.n_tokens: int = 0
        self.sum_sq: torch.Tensor | None = None
        self.col_absmax: torch.Tensor | None = None
        self.top_tok_amax: torch.Tensor | None = None

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        x_2d = x.detach().reshape(-1, self.in_features)
        x_f32 = x_2d.to(torch.float32)
        n_tok = x_f32.shape[0]
        if n_tok == 0:
            return
        self.n_tokens += n_tok

        batch_sum_sq = (x_f32 * x_f32).sum(dim=0, dtype=torch.float64)
        self.sum_sq = batch_sum_sq if self.sum_sq is None else self.sum_sq + batch_sum_sq

        abs_x = x_f32.abs()
        batch_col_max = abs_x.amax(dim=0)
        self.col_absmax = batch_col_max if self.col_absmax is None else torch.maximum(self.col_absmax, batch_col_max)

        tok_amax = abs_x.amax(dim=-1)
        if self.top_tok_amax is None:
            k = min(self.top_k, tok_amax.numel())
            self.top_tok_amax = torch.topk(tok_amax, k=k, largest=True, sorted=True).values
        else:
            merged = torch.cat([self.top_tok_amax, tok_amax], dim=0)
            k = min(self.top_k, merged.numel())
            self.top_tok_amax = torch.topk(merged, k=k, largest=True, sorted=True).values

    def finalize(self) -> dict[str, Any]:
        if self.n_tokens == 0 or self.sum_sq is None or self.top_tok_amax is None or self.col_absmax is None:
            raise RuntimeError("Layer received 0 tokens during calibration!")

        col_rms = torch.sqrt((self.sum_sq / float(self.n_tokens)).clamp(min=1e-24)).to(torch.float32).cpu()
        col_amax = self.col_absmax.to(torch.float32).cpu()
        top_cpu = self.top_tok_amax.to(torch.float32).cpu()
        n_buf = top_cpu.numel()

        def _pct(q: float) -> float:
            rank = int(round((1.0 - q) * self.n_tokens))
            rank = max(0, min(rank, n_buf - 1))
            return float(top_cpu[rank].item())

        absmax = float(top_cpu[0].item())
        med_rms = float(col_rms.median().item())
        outlier_ratio = absmax / max(med_rms, 1e-12)

        return {
            "in_features": self.in_features,
            "n_tokens": self.n_tokens,
            "absmax": absmax,
            "token_p99999": _pct(0.99999),
            "token_p9999": _pct(0.9999),
            "token_p999": _pct(0.999),
            "col_rms": col_rms,
            "col_absmax": col_amax,
            "median_col_rms": med_rms,
            "max_col_rms": float(col_rms.max().item()),
            "outlier_ratio": outlier_ratio,
        }


@torch.no_grad()
def collect_activation_stats(
    model: nn.Module,
    cal_input_ids: torch.Tensor,
    batch_size: int = 8,
    exclude_modules: Iterable[str] = DEFAULT_EXCLUDE_MODULES,
    exclude_prefixes: Iterable[str] = DEFAULT_EXCLUDE_PREFIXES,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run pure-PyTorch forward passes over ``cal_input_ids`` (``[N_seq, SeqLen]``) with forward pre-hooks."""
    model.eval()
    device = next(model.parameters()).device

    target_names = get_target_linear_names(
        model,
        exclude_modules=exclude_modules,
        exclude_prefixes=exclude_prefixes,
    )
    name_to_mod = dict(model.named_modules())

    total_tokens = int(cal_input_ids.numel())
    top_k = compute_dynamic_top_k(total_tokens)

    accumulators: dict[str, _LayerStatsAccumulator] = {}
    handles: list[torch.utils.hooks.RemovableHandle] = []

    def _make_pre_hook(layer_name: str):
        acc = accumulators[layer_name]

        def _hook(_module: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
            if inputs and isinstance(inputs[0], torch.Tensor):
                acc.update(inputs[0])

        return _hook

    for lname in target_names:
        mod = name_to_mod[lname]
        assert isinstance(mod, nn.Linear)
        accumulators[lname] = _LayerStatsAccumulator(in_features=mod.in_features, top_k=top_k)
        handles.append(mod.register_forward_pre_hook(_make_pre_hook(lname)))

    t0 = time.perf_counter()
    n_seqs = cal_input_ids.shape[0]
    n_batches = (n_seqs + batch_size - 1) // batch_size

    try:
        for b_idx in range(n_batches):
            start = b_idx * batch_size
            end = min(start + batch_size, n_seqs)
            batch_ids = cal_input_ids[start:end].to(device=device, dtype=torch.long, non_blocking=True)
            model(input_ids=batch_ids, use_cache=False)

            if verbose and ((b_idx + 1) % 8 == 0 or (b_idx + 1) == n_batches):
                elapsed = time.perf_counter() - t0
                msg = f"[pyfp4.calibrate] batch {b_idx + 1:3d}/{n_batches} ({end:3d}/{n_seqs} seqs) | elapsed={elapsed:.1f}s"
                logger.info(msg)
                print(f"  {msg}", flush=True)
    finally:
        for h in handles:
            h.remove()

    elapsed_total = round(time.perf_counter() - t0, 2)
    layer_stats: dict[str, Any] = {}
    skipped_zero_tok: list[str] = []
    for lname in target_names:
        if accumulators[lname].n_tokens == 0:
            skipped_zero_tok.append(lname)
            continue
        layer_stats[lname] = accumulators[lname].finalize()

    ranked = sorted(
        [(lname, st["outlier_ratio"], st["absmax"], st["token_p9999"]) for lname, st in layer_stats.items()],
        key=lambda x: x[1],
        reverse=True,
    )

    if verbose:
        print(
            f"[pyfp4.calibrate] Collected exact stats for {len(layer_stats)} linears "
            f"(top_k={top_k}, skipped_0tok={len(skipped_zero_tok)}) "
            f"over {n_seqs}x{cal_input_ids.shape[1]} tokens in {elapsed_total}s.",
            flush=True,
        )

    return {
        "schema_version": 2,
        "n_linears": len(layer_stats),
        "skipped_zero_token_linears": skipped_zero_tok,
        "n_sequences": int(n_seqs),
        "seq_len": int(cal_input_ids.shape[1]),
        "total_tokens": total_tokens,
        "top_k_buffer": top_k,
        "elapsed_seconds": elapsed_total,
        "exclude_modules": list(exclude_modules),
        "top_outlier_layers": [
            {"layer": lname, "outlier_ratio": round(ratio, 3), "absmax": round(amax, 5), "token_p9999": round(p9999, 5)}
            for lname, ratio, amax, p9999 in ranked[:20]
        ],
        "layers": layer_stats,
    }
