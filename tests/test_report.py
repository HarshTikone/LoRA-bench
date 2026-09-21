"""The final report must be derived from a complete, held-out run."""

from __future__ import annotations

import pytest

from lora_bench.eval import BenchmarkManifest, BenchmarkRecord
from lora_bench.report import render_report


def manifest(**changes):
    fields = dict(
        git_sha="abc123",
        lora_bench_version="0.1.0",
        base_model="base/model",
        base_model_revision=None,
        adapter_path="adapter",
        quant_level="Q4_K_M",
        gguf_converter_commit="converter",
        gguf_quantizer_version="quantizer",
        gpu_name=None,
        gpu_driver_version=None,
        transformers_version="1",
        peft_version="1",
        bitsandbytes_version="1",
        torch_version="1",
        split="test",
        subset_size=1,
        max_new_tokens=20,
        greedy=True,
        data_prep_manifest={},
    )
    fields.update(changes)
    return BenchmarkManifest(**fields)


def records():
    return [
        BenchmarkRecord(
            example_id="ex1",
            cve_id="CVE-1",
            variant=variant,
            prediction=prediction,
            reference="safe code",
            latency_seconds=1.0,
            input_tokens=10,
            output_tokens=5,
            max_new_tokens=20,
        )
        for variant, prediction in (
            ("base", "unsafe code"),
            ("finetuned", "safe code"),
            ("quantized", "wrong"),
        )
    ]


def test_report_includes_real_results_and_failures():
    report = render_report(records(), manifest())
    assert "abc123" in report
    assert "1 improved" in report
    assert "1 regressed" in report
    assert "ex1" in report
    assert "merge drift" in report


def test_report_rejects_missing_variant():
    with pytest.raises(ValueError, match="all three"):
        render_report(records()[:2], manifest())


def test_report_rejects_duplicates_and_manifest_mismatch():
    with pytest.raises(ValueError, match="duplicate"):
        render_report(records() + [records()[0]], manifest())
    with pytest.raises(ValueError, match="manifest expects"):
        render_report(records(), manifest(subset_size=2))
    with pytest.raises(ValueError, match="held-out"):
        render_report(records(), manifest(split="val"))


def test_report_rejects_cross_variant_reference_mismatch():
    changed = records()
    changed[1].reference = "different fix"
    with pytest.raises(ValueError, match="reference disagrees"):
        render_report(changed, manifest())
