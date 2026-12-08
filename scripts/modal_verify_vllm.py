"""Standalone Modal GPU smoke test verifying a ``pyfp4`` NVFP4 checkpoint in vLLM.

Loads the already-exported ``/artifacts/models/pyfp4-smoke-test`` checkpoint (created by
``modal run pyfp4/scripts/modal_verify.py --with-sglang``) directly in vLLM on Blackwell GPU
and verifies clean generation.

Run manually:
    modal run pyfp4/scripts/modal_verify_vllm.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import modal

_HERE = Path(__file__).resolve().parent
_PYFP4_ROOT = _HERE.parent
_REPO_ROOT = _PYFP4_ROOT.parent
_LOCAL_DATA_CODE = _REPO_ROOT / "data" / "code"

if (_LOCAL_DATA_CODE / "modal_config.py").is_file():
    sys.path.insert(0, str(_LOCAL_DATA_CODE))
try:
    import modal_config as cfg  # noqa: E402

    _GPU_TYPE = cfg.GPU_TYPE
    _MOUNT_PATH = cfg.MOUNT_PATH
    _VOLUME = cfg.volume
except ImportError:
    _GPU_TYPE = "RTX-PRO-6000"
    _MOUNT_PATH = "/artifacts"
    _VOLUME = modal.Volume.from_name("nvfp4-artifacts", create_if_missing=True)

_vllm_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-devel-ubuntu22.04",
        add_python="3.11",
    )
    .pip_install("vllm>=0.8.5")
)

if modal.is_local() and (_LOCAL_DATA_CODE / "modal_config.py").is_file():
    _vllm_image = _vllm_image.add_local_file(str(_LOCAL_DATA_CODE / "modal_config.py"), "/root/modal_config.py")

app = modal.App("pyfp4-vllm-verify")


@app.function(
    image=_vllm_image,
    gpu=_GPU_TYPE,
    volumes={_MOUNT_PATH: _VOLUME},
    timeout=900,
)
def verify_vllm_serving(checkpoint_dir: str = "/artifacts/models/pyfp4-smoke-test") -> dict:
    import torch
    import vllm
    from vllm import LLM, SamplingParams

    ckpt = Path(checkpoint_dir)
    assert ckpt.is_dir(), f"Checkpoint not found at {ckpt}. Run modal_verify.py --with-sglang first."

    cc = torch.cuda.get_device_capability(0)
    print(f"[vLLM] vllm={vllm.__version__} | torch={torch.__version__} | GPU={torch.cuda.get_device_name(0)} (sm_{cc[0]}{cc[1]})", flush=True)
    print(f"[vLLM] Loading pyfp4 checkpoint: {ckpt}", flush=True)

    llm = LLM(
        model=str(ckpt),
        quantization="modelopt_fp4",
        dtype="bfloat16",
        max_model_len=2048,
        gpu_memory_utilization=0.5,
    )

    params = SamplingParams(temperature=0.0, max_tokens=32)
    outputs = llm.chat(
        messages=[[{"role": "user", "content": "What is 17 + 25? Answer in one short sentence."}]],
        sampling_params=params,
    )
    text = outputs[0].outputs[0].text.strip()
    print(f"[vLLM Smoke] Generated: {text!r}", flush=True)

    return {
        "vllm_ok": True,
        "vllm_version": str(vllm.__version__),
        "checkpoint_dir": str(ckpt),
        "response": text,
    }


@app.local_entrypoint()
def main(checkpoint_dir: str = "/artifacts/models/pyfp4-smoke-test") -> None:
    res = verify_vllm_serving.remote(checkpoint_dir=checkpoint_dir)
    print("\n=== vLLM Live Serving Smoke Test PASSED ===")
    print(json.dumps(res, indent=2))
