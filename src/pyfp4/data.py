"""Flexible calibration token loader for ``pyfp4``.

Supports:
  * Built-in streaming presets: ``"fineweb_ultrachat"`` (default 50/50 mix), ``"fineweb"``,
    ``"ultrachat"``, ``"wikitext2"``
  * Pre-tokenized ``torch.Tensor`` or ``.pt`` file path
  * Custom ``list[str]`` / sequence of raw text strings
  * Custom Hugging Face dataset spec (``"hf:<repo_id>"`` or ``"hf:<repo_id>:<config>"``)
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Sequence

import torch


def _resolve_eos_id(tokenizer: Any) -> int | None:
    """Safely normalize ``tokenizer.eos_token_id`` (may be int, list[int], or None)."""
    eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos, (list, tuple)):
        return int(eos[0]) if len(eos) > 0 else None
    if eos is not None:
        return int(eos)
    return None


def _pack_texts(
    texts: Sequence[Any],
    tokenizer: Any,
    n_samples: int,
    seq_len: int,
) -> list[list[int]]:
    eos_id = _resolve_eos_id(tokenizer)
    seqs: list[list[int]] = []
    buf: list[int] = []
    for item in texts:
        if isinstance(item, dict):
            text = item.get("text") or item.get("content") or item.get("prompt") or ""
        else:
            text = item
        if not isinstance(text, str) or not text:
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            continue
        buf.extend(ids)
        if eos_id is not None:
            buf.append(eos_id)
        while len(buf) >= seq_len and len(seqs) < n_samples:
            seqs.append(buf[:seq_len])
            buf = buf[seq_len:]
        if len(seqs) >= n_samples:
            break
    if not seqs and buf:
        seqs.append(buf[:seq_len])
    if not seqs:
        raise ValueError("Calibration text list produced 0 tokens. Provide longer text samples.")
    return seqs


def _stream_fineweb(tokenizer: Any, n_samples: int, seq_len: int, seed: int) -> list[list[int]]:
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=2000)
    eos_id = _resolve_eos_id(tokenizer)
    seqs: list[list[int]] = []
    buf: list[int] = []
    for row in ds:
        text = row.get("text", "")
        if not text:
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            continue
        buf.extend(ids)
        if eos_id is not None:
            buf.append(eos_id)
        while len(buf) >= seq_len and len(seqs) < n_samples:
            seqs.append(buf[:seq_len])
            buf = buf[seq_len:]
        if len(seqs) >= n_samples:
            break
    if len(seqs) < n_samples:
        raise RuntimeError(f"FineWeb-Edu stream yielded only {len(seqs)}/{n_samples} sequences.")
    return seqs


def _stream_ultrachat(tokenizer: Any, n_samples: int, seq_len: int, seed: int) -> list[list[int]]:
    from datasets import load_dataset

    if not getattr(tokenizer, "chat_template", None):
        raise ValueError("Tokenizer has no chat_template for UltraChat formatting.")

    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=2000)
    seqs: list[list[int]] = []
    buf: list[int] = []
    for row in ds:
        messages = row.get("messages", [])
        if not messages:
            continue
        formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        ids = tokenizer.encode(formatted, add_special_tokens=False)
        if not ids:
            continue
        buf.extend(ids)
        while len(buf) >= seq_len and len(seqs) < n_samples:
            seqs.append(buf[:seq_len])
            buf = buf[seq_len:]
        if len(seqs) >= n_samples:
            break
    if len(seqs) < n_samples:
        raise RuntimeError(f"UltraChat stream yielded only {len(seqs)}/{n_samples} sequences.")
    return seqs


def _load_wikitext2(tokenizer: Any, n_samples: int, seq_len: int, seed: int) -> list[list[int]]:
    from datasets import load_dataset

    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    texts = [row["text"] for row in ds if row.get("text", "").strip()]
    rng = random.Random(seed)
    rng.shuffle(texts)
    return _pack_texts(texts, tokenizer, n_samples=n_samples, seq_len=seq_len)


def _stream_hf_custom(spec: str, tokenizer: Any, n_samples: int, seq_len: int, seed: int) -> list[list[int]]:
    from datasets import load_dataset

    parts = spec[len("hf:") :].split(":", 1)
    repo_id = parts[0]
    subset = parts[1] if len(parts) > 1 and parts[1] else None
    ds = load_dataset(repo_id, subset, split="train", streaming=True) if subset else load_dataset(repo_id, split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=2000)
    eos_id = _resolve_eos_id(tokenizer)
    seqs: list[list[int]] = []
    buf: list[int] = []
    for row in ds:
        text = row.get("text") or row.get("content") or row.get("prompt") or ""
        if not isinstance(text, str) or not text.strip():
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            continue
        buf.extend(ids)
        if eos_id is not None:
            buf.append(eos_id)
        while len(buf) >= seq_len and len(seqs) < n_samples:
            seqs.append(buf[:seq_len])
            buf = buf[seq_len:]
        if len(seqs) >= n_samples:
            break
    if not seqs:
        raise RuntimeError(f"Custom HF dataset {spec!r} yielded 0 calibration sequences.")
    return seqs


def load_calibration_tokens(
    calibration: str | Path | Sequence[str] | torch.Tensor,
    tokenizer: Any | None = None,
    n_samples: int = 128,
    seq_len: int = 2048,
    seed: int = 42,
    verbose: bool = True,
) -> torch.Tensor:
    """Return a contiguous ``torch.int64`` calibration tensor of shape ``[N, seq_len]``."""
    # 1. Direct torch.Tensor
    if isinstance(calibration, torch.Tensor):
        if calibration.ndim != 2:
            raise ValueError(f"Calibration tensor must be 2D [N, L], got shape {tuple(calibration.shape)}")
        n_use = min(int(n_samples), int(calibration.shape[0]))
        l_use = min(int(seq_len), int(calibration.shape[1]))
        return calibration[:n_use, :l_use].to(dtype=torch.long).contiguous().cpu()

    # 2. Local .pt file path
    if isinstance(calibration, Path) or (
        isinstance(calibration, str) and (calibration.endswith(".pt") or calibration.endswith(".pth") or Path(calibration).is_file())
    ):
        cpath = Path(calibration)
        if not cpath.is_file():
            raise FileNotFoundError(f"Calibration tensor file not found: {cpath}")
        loaded = torch.load(str(cpath), map_location="cpu", weights_only=True)
        if not isinstance(loaded, torch.Tensor) or loaded.ndim != 2:
            raise ValueError(f"Expected 2D token ID tensor in {cpath}, got {type(loaded).__name__}")
        n_use = min(int(n_samples), int(loaded.shape[0]))
        l_use = min(int(seq_len), int(loaded.shape[1]))
        if verbose:
            print(f"[pyfp4.data] Loaded calibration tensor {cpath}: using {n_use}x{l_use} (of {tuple(loaded.shape)})", flush=True)
        return loaded[:n_use, :l_use].to(dtype=torch.long).contiguous()

    if tokenizer is None:
        raise ValueError("`tokenizer` is required when `calibration` is a dataset preset or list of text strings.")

    # 3. Sequence of raw text strings
    if not isinstance(calibration, str):
        seqs = _pack_texts(list(calibration), tokenizer, n_samples=n_samples, seq_len=seq_len)
        return torch.tensor(seqs, dtype=torch.long)

    preset = calibration.strip().lower()
    if preset == "fineweb_ultrachat":
        has_chat = bool(getattr(tokenizer, "chat_template", None))
        if not has_chat:
            if verbose:
                print("[pyfp4.data] Tokenizer has no chat_template; falling back from 'fineweb_ultrachat' to 'fineweb'.", flush=True)
            seqs = _stream_fineweb(tokenizer, n_samples=n_samples, seq_len=seq_len, seed=seed)
        else:
            n_fw = n_samples // 2
            n_uc = n_samples - n_fw
            if verbose:
                print(f"[pyfp4.data] Streaming 50/50 FineWeb-Edu ({n_fw}) + UltraChat ({n_uc}) x {seq_len} tokens...", flush=True)
            fw = _stream_fineweb(tokenizer, n_samples=n_fw, seq_len=seq_len, seed=seed) if n_fw > 0 else []
            uc = _stream_ultrachat(tokenizer, n_samples=n_uc, seq_len=seq_len, seed=seed) if n_uc > 0 else []
            seqs = fw + uc
            random.Random(seed).shuffle(seqs)
        return torch.tensor(seqs, dtype=torch.long)

    if preset == "fineweb":
        if verbose:
            print(f"[pyfp4.data] Streaming FineWeb-Edu ({n_samples} x {seq_len} tokens)...", flush=True)
        return torch.tensor(_stream_fineweb(tokenizer, n_samples=n_samples, seq_len=seq_len, seed=seed), dtype=torch.long)

    if preset == "ultrachat":
        if verbose:
            print(f"[pyfp4.data] Streaming UltraChat 200k ({n_samples} x {seq_len} tokens)...", flush=True)
        return torch.tensor(_stream_ultrachat(tokenizer, n_samples=n_samples, seq_len=seq_len, seed=seed), dtype=torch.long)

    if preset == "wikitext2":
        if verbose:
            print(f"[pyfp4.data] Loading WikiText-2 ({n_samples} x {seq_len} tokens)...", flush=True)
        return torch.tensor(_load_wikitext2(tokenizer, n_samples=n_samples, seq_len=seq_len, seed=seed), dtype=torch.long)

    if preset.startswith("hf:"):
        if verbose:
            print(f"[pyfp4.data] Streaming custom HF dataset {calibration!r} ({n_samples} x {seq_len})...", flush=True)
        return torch.tensor(_stream_hf_custom(calibration, tokenizer, n_samples=n_samples, seq_len=seq_len, seed=seed), dtype=torch.long)

    raise ValueError(
        f"Unknown calibration source {calibration!r}. Expected 'fineweb_ultrachat', 'fineweb', "
        "'ultrachat', 'wikitext2', 'hf:<repo_id>', a .pt file path, list[str], or torch.Tensor."
    )
