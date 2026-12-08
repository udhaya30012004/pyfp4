# `pyfp4` — Pure-PyTorch Blackwell NVFP4 Quantization

**`pyfp4`** is a lightweight, 100% pure-PyTorch **NVFP4** (4-bit FP4 E2M1 + two-level FP8 E4M3 / FP32 micro-block scaling) quantizer for modern causal LLMs — with **zero dependency on NVIDIA ModelOpt or custom CUDA extensions**.

It exports standard Hugging Face `modelopt` NVFP4 checkpoints (`safetensors` + `hf_quant_config.json`) that run natively on NVIDIA Blackwell GPUs (`SM100` / `SM120`) in **SGLang** *(live-verified)*, **vLLM** *(live-verified)*, and **TensorRT-LLM** *(format-compatible)*.

---

## Key Features

- **W4A4-Gated SmoothQuant:** Handles activation outliers by shifting spikes into weights — automatically testing each layer and only applying smoothing when simulated W4A4 MSE improves.
- **4-Stage FP64-Cholesky Sequential GPTQ + Adaptive 4/6 Scaling:** Handles weight rounding error step by step with Hessian-diagonal-weighted block-16 scale selection (`{6.0, 4.0, 5.0, 4.5, 3.5}`) and guaranteed per-layer AW-4/6 safety fallback.
- **Automatic Dynamic Outlier Protection:** Automatically identifies the worst activation-outlier layers (top ~14% `down_proj`) and preserves them in BF16 — zero hardcoded layer indices.
- **Model-Agnostic Export:** Works across Llama, Qwen2.5/3 (biases & QK-Norms), Mistral, Gemma (`1 + weight` RMSNorm), and MoE models (auto-skipping router gates & non-16-aligned linears), with automatic >4 GB safetensors sharding and a built-in Pre-Save Integrity Gate.

---

## Installation

```bash
pip install pyfp4
```

*(Requires Python >= 3.10 and PyTorch >= 2.4 with `torch.float8_e4m3fn` support.)*

---

## Quickstart

### 1. Python API

```python
import pyfp4

# Quantize using default best methodology (SmoothQuant + GPTQ + Adaptive 4/6 + Outlier BF16)
result = pyfp4.quantize(
    "meta-llama/Llama-3.2-3B-Instruct",
    output_dir="./llama-3b-nvfp4",
)
print(result)

# Verify exported checkpoint on disk
report = pyfp4.verify_checkpoint("./llama-3b-nvfp4")
print(report)
```

For maximum benchmark accuracy (512 calibration sequences):

```python
import pyfp4

cfg = pyfp4.NVFP4Config.high_accuracy()
result = pyfp4.quantize("meta-llama/Llama-3.2-3B-Instruct", "./llama-3b-nvfp4", config=cfg)
```

### 2. Command-Line Interface (CLI)

```bash
# Default (SmoothQuant + GPTQ + Adaptive 4/6 + Outlier BF16, 128 samples)
pyfp4 quantize meta-llama/Llama-3.2-3B-Instruct -o ./llama-3b-nvfp4

# Maximum accuracy preset (512 samples)
pyfp4 quantize meta-llama/Llama-3.2-3B-Instruct -o ./llama-3b-nvfp4 --preset high-accuracy

# Fast non-GPTQ mode (~60s on 3B)
pyfp4 quantize meta-llama/Llama-3.2-3B-Instruct -o ./llama-3b-nvfp4 --preset fast

# Verify an exported checkpoint
pyfp4 verify ./llama-3b-nvfp4

# Print environment & Blackwell GPU info
pyfp4 info
```

---

## Serving Exported Models

`pyfp4` is an **offline quantizer** — it is not needed on the production inference server.

### SGLang *(Verified on NVIDIA RTX PRO 6000 Blackwell)*
```bash
python -m sglang.launch_server \
  --model-path ./llama-3b-nvfp4 \
  --quantization modelopt_fp4 \
  --port 30000
```

### vLLM *(Verified on NVIDIA RTX PRO 6000 Blackwell)*
```bash
vllm serve ./llama-3b-nvfp4 --quantization modelopt_fp4
```

### TensorRT-LLM *(Format-Compatible)*
```bash
trtllm-serve ./llama-3b-nvfp4
```

---

## Benchmark Summary (`meta-llama/Llama-3.2-3B-Instruct`, RTX PRO 6000 · SGLang)

| Method | FineWeb PPL ↓ | KL vs. BF16 ↓ | Token Agreement ↑ | 5-Task Retention ↑ | Single-User Speed ↑ | Model VRAM ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BF16 Baseline** | `10.22` | `0.0000` | `100.00%` | `100.00%` | `184.8 tok/s` | `6.06 GB` |
| **FP8 (W8A8-PC)** | `10.28` | `0.0133` | `95.72%` | `98.67%` | `168.5 tok/s` | `3.49 GB` |
| **NVIDIA ModelOpt NVFP4** | `10.74` | `0.1022` | `85.43%` | `90.83%` | `347.7 tok/s` | `2.30 GB` |
| **`pyfp4` (`high_accuracy`)** | **`10.57`** | **`0.0651`** | **`88.73%`** | **`92.80%`** | **`350.4 tok/s`** | **`2.44 GB`** |

Compared to NVIDIA ModelOpt NVFP4, **`pyfp4`** reduces KL divergence by **36.3%**, improves 5-task accuracy retention by **+1.97 pp**, and achieves **1.90×** single-user decode speedup and **-59.7%** GPU memory vs. BF16.

---

## License

Apache License 2.0 — see [LICENSE](LICENSE).
