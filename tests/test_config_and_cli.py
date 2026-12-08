"""Non-torch unit tests for config, presets, shard size parsing, lazy imports, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import pyfp4
from pyfp4 import NVFP4Config, QuantizationResult, __version__, parse_shard_size
from pyfp4.cli import build_parser, main


def test_version_and_lazy_import() -> None:
    assert isinstance(__version__, str) and len(__version__) >= 5
    assert hasattr(pyfp4, "NVFP4Config")
    assert hasattr(pyfp4, "QuantizationResult")


def test_parse_shard_size() -> None:
    assert parse_shard_size(4096) == 4096
    assert parse_shard_size("4GB") == 4_000_000_000
    assert parse_shard_size("512 MB") == 512_000_000
    assert parse_shard_size("1.5gb") == 1_500_000_000
    with pytest.raises(ValueError):
        parse_shard_size(0)
    with pytest.raises(ValueError):
        parse_shard_size("invalid")
    with pytest.raises(ValueError):
        parse_shard_size(True)  # type: ignore[arg-type]


def test_config_presets_and_validation() -> None:
    d = NVFP4Config()
    assert d.method == "gptq" and d.smooth is True and d.protect_outliers is True
    assert d.n_calib_samples == 128 and d.max_shard_bytes == 4_000_000_000

    hi = NVFP4Config.from_preset("high-accuracy")
    assert hi.method == "gptq" and hi.n_calib_samples == 512 and hi.protect_outliers is True

    fast = NVFP4Config.from_preset("fast")
    assert fast.method == "aw_4o6" and fast.smooth is False and fast.protect_outliers is True

    pure = NVFP4Config.from_preset("pure-fp4")
    assert pure.method == "gptq" and pure.protect_outliers is False

    rtn = NVFP4Config.from_preset("rtn")
    assert rtn.method == "rtn" and rtn.input_scale_policy == "absmax" and rtn.smooth is False

    with pytest.raises(ValueError):
        NVFP4Config.from_preset("unknown")
    with pytest.raises(ValueError):
        NVFP4Config(method="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        NVFP4Config(outlier_pct=1.5)


def test_result_serialization(tmp_path: Path) -> None:
    res = QuantizationResult(
        output_dir=str(tmp_path / "out"),
        method="gptq",
        quantized_linears=192,
        total_eligible_linears=196,
        excluded_modules=["lm_head"],
        dynamic_outliers=["model.layers.1.mlp.down_proj"],
        shard_files=["model.safetensors"],
        safetensors_bytes=2_440_000_000,
        mean_unweighted_mse=1.23e-4,
        elapsed_seconds=42.5,
    )
    assert "192/196" in str(res)
    report_file = res.save_json(tmp_path / "report.json")
    loaded = json.loads(report_file.read_text(encoding="utf-8"))
    assert loaded["quantized_linears"] == 192
    assert loaded["method"] == "gptq"


def test_cli_parser_and_info(capsys: pytest.CaptureFixture[str]) -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "quantize",
            "meta-llama/Llama-3.2-3B-Instruct",
            "-o",
            "./out",
            "--preset",
            "high-accuracy",
            "--samples",
            "256",
            "--no-smooth",
        ]
    )
    assert args.command == "quantize"
    assert args.preset == "high-accuracy"
    assert args.samples == 256
    assert args.no_smooth is True

    rc = main(["info"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["pyfp4_version"] == __version__
    assert "python_version" in out
