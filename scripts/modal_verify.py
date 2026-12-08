"""Modal GPU end-to-end verification script for the built ``pyfp4`` wheel.

Verifies the actual packaged ``pyfp4/dist/pyfp4-*.whl`` inside a fresh Linux CUDA 12.8
container (ZERO nvidia-modelopt, ZERO llmcompressor, ZERO Scratch/ files):
  1. Runs the complete ``pytest tests/`` suite on live GPU/PyTorch.
  2. Runs ``pyfp4 quantize`` via the installed CLI on ``Llama-3.2-3B-Instruct``.
  3. Runs ``pyfp4 verify`` to confirm every SGLang / vLLM / TensorRT-LLM wire invariant.
  4. Optional ``--with-sglang``: boots SGLang on the exported checkpoint and generates text.

Run manually:
    modal run pyfp4/scripts/modal_verify.py
    modal run pyfp4/scripts/modal_verify.py --with-sglang
"""

from __future__ import annotations

import json
import subprocess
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
    _DEFAULT_MODEL = cfg.PATHS["base_model"]
    _DEFAULT_CAL = cfg.PATHS["cal_tensor"]
    _SGLANG_IMAGE = cfg.sglang_image
except ImportError:
    # Standalone fallback when cloned directly from https://github.com/udhaya30012004/pyfp4
    _GPU_TYPE = "RTX-PRO-6000"
    _MOUNT_PATH = "/artifacts"
    _VOLUME = modal.Volume.from_name("nvfp4-artifacts", create_if_missing=True)
    _DEFAULT_MODEL = "meta-llama/Llama-3.2-3B-Instruct"
    _DEFAULT_CAL = "fineweb_ultrachat"
    _SGLANG_IMAGE = modal.Image.from_registry("lmsysorg/sglang:v0.5.17-cu129-runtime", add_python="3.11")


def _find_latest_wheel() -> Path | None:
    dist_dir = _PYFP4_ROOT / "dist"
    if not dist_dir.is_dir():
        return None
    wheels = sorted(dist_dir.glob("pyfp4-*.whl"))
    return wheels[-1] if wheels else None


_verify_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-devel-ubuntu22.04",
        add_python="3.11",
    )
    .pip_install(
        "torch>=2.7.0",
        index_url="https://download.pytorch.org/whl/cu128",
    )
    .pip_install(
        "transformers>=4.48.0,<5.0.0",
        "accelerate>=1.3.0",
        "safetensors>=0.5.0",
        "datasets>=2.20.0",
        "tqdm>=4.67.0",
        "pytest>=8.0.0",
    )
)

if modal.is_local():
    _wheel = _find_latest_wheel()
    if _wheel is None:
        raise FileNotFoundError(
            f"No built wheel found in {_PYFP4_ROOT / 'dist'}. Run `python -m build pyfp4` first."
        )
    _verify_image = (
        _verify_image
        .add_local_file(str(_wheel), f"/root/{_wheel.name}", copy=True)
        .run_commands(f"pip install --no-deps /root/{_wheel.name}")
        .add_local_dir(str(_PYFP4_ROOT / "tests"), "/root/pyfp4_tests")
    )
    if (_LOCAL_DATA_CODE / "modal_config.py").is_file():
        _verify_image = _verify_image.add_local_file(str(_LOCAL_DATA_CODE / "modal_config.py"), "/root/modal_config.py")

app = modal.App("pyfp4-wheel-verify")


@app.function(
    image=_verify_image,
    gpu=_GPU_TYPE,
    volumes={_MOUNT_PATH: _VOLUME},
    timeout=1800,
)
def verify_wheel_on_gpu(
    samples: int = 64,
    save_to_volume: bool = False,
) -> dict:
    import importlib.util

    # 1. Confirm zero ModelOpt / zero llmcompressor
    assert importlib.util.find_spec("modelopt") is None, "nvidia-modelopt must NOT be installed!"
    assert importlib.util.find_spec("llmcompressor") is None, "llmcompressor must NOT be installed!"
    print("[1/4] Confirmed ZERO nvidia-modelopt and ZERO llmcompressor installed.", flush=True)

    # 2. Check `pyfp4 info`
    info_out = subprocess.check_output(["pyfp4", "info"], text=True)
    print(f"[2/4] `pyfp4 info`:\n{info_out}", flush=True)

    # 3. Run full pytest suite on GPU
    print("[3/4] Running full pytest suite...", flush=True)
    subprocess.check_call(["pytest", "/root/pyfp4_tests", "-v"])

    # 4. Run real CLI quantization + verification on Llama-3.2-3B-Instruct
    out_dir = f"{_MOUNT_PATH}/models/pyfp4-smoke-test" if save_to_volume else "/tmp/pyfp4_smoke"
    cmd_q = [
        "pyfp4",
        "quantize",
        _DEFAULT_MODEL,
        "-o",
        out_dir,
        "--calibration",
        _DEFAULT_CAL,
        "--samples",
        str(samples),
        "--save-report",
        "/tmp/pyfp4_report.json",
    ]
    print(f"[4/4] Running CLI: {' '.join(cmd_q)}", flush=True)
    subprocess.check_call(cmd_q)

    verify_out = subprocess.check_output(["pyfp4", "verify", out_dir], text=True)
    print(f"[Verify] `pyfp4 verify`:\n{verify_out}", flush=True)

    if save_to_volume:
        _VOLUME.commit()

    return {
        "info": json.loads(info_out),
        "quant_report": json.loads(Path("/tmp/pyfp4_report.json").read_text(encoding="utf-8")),
        "verify_report": json.loads(verify_out),
        "checkpoint_dir": out_dir,
    }


@app.function(
    image=_SGLANG_IMAGE,
    gpu=_GPU_TYPE,
    volumes={_MOUNT_PATH: _VOLUME},
    timeout=900,
)
def verify_sglang_serving(checkpoint_dir: str) -> dict:
    import time
    import urllib.request

    proc = subprocess.Popen(
        [
            "python3",
            "-m",
            "sglang.launch_server",
            "--model-path",
            checkpoint_dir,
            "--quantization",
            "modelopt_fp4",
            "--fp4-gemm-backend",
            "flashinfer_cutlass",
            "--port",
            "30000",
            "--host",
            "127.0.0.1",
        ],
    )
    try:
        # Wait for health check
        deadline = time.time() + 300
        ready = False
        while time.time() < deadline:
            try:
                with urllib.request.urlopen("http://127.0.0.1:30000/health", timeout=2) as resp:
                    if resp.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(2)
        assert ready, "SGLang server failed to start within 300s!"

        payload = json.dumps(
            {
                "model": "default",
                "messages": [{"role": "user", "content": "What is 17 + 25? Answer in one short sentence."}],
                "max_tokens": 32,
                "temperature": 0.0,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            "http://127.0.0.1:30000/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        text = body["choices"][0]["message"]["content"]
        print(f"[SGLang Smoke] Generated: {text!r}", flush=True)
        return {"sglang_ok": True, "response": text}
    finally:
        proc.terminate()
        proc.wait(timeout=15)


@app.local_entrypoint()
def main(samples: int = 64, with_sglang: bool = False) -> None:
    res = verify_wheel_on_gpu.remote(samples=samples, save_to_volume=with_sglang)
    print("\n=== pyfp4 Wheel GPU Verification PASSED ===")
    print(json.dumps(res["verify_report"], indent=2))
    if with_sglang:
        sg = verify_sglang_serving.remote(res["checkpoint_dir"])
        print("\n=== SGLang Live Serving Smoke Test PASSED ===")
        print(json.dumps(sg, indent=2))
