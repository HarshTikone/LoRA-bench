"""Tests for the benchmark harness.

The previous review's lesson: "the harness imports no torch" is not evidence
that the harness computes correct numbers. These tests target the numbers.
"""

from __future__ import annotations

import json

import pytest

from lora_bench.eval import (
    DEFAULT_FAILURE_SIMILARITY_THRESHOLD,
    VARIANTS,
    BenchmarkManifest,
    BenchmarkRecord,
    bootstrap_ci,
    compare_variants,
    exact_match,
    extract_code,
    find_failure_cases,
    latency_stats,
    normalize_code,
    percentile,
    read_benchmark_jsonl,
    read_benchmark_manifest,
    regressions,
    render_markdown_table,
    sequence_similarity,
    summarize_all,
    summarize_variant,
    validate_comparable,
    write_benchmark_jsonl,
    write_benchmark_manifest,
)


def make_record(**overrides):
    base = dict(
        example_id="ex-0001",
        cve_id="CVE-2021-0001",
        variant="base",
        prediction="x = 1",
        reference="x = 1",
        latency_seconds=1.0,
        input_tokens=100,
        output_tokens=50,
        max_new_tokens=300,
    )
    base.update(overrides)
    return BenchmarkRecord(**base)


# --------------------------------------------------------------- percentile


@pytest.mark.parametrize(
    "n,expected",
    [(5, 5), (20, 19), (100, 95), (200, 190)],
)
def test_percentile_p95_is_nearest_rank(n, expected):
    """The naive form returns max for every n <= 20; this must not."""
    assert percentile(list(range(1, n + 1)), 0.95) == expected


def test_p95_is_distinct_from_max_at_n20():
    stats = latency_stats([float(i) for i in range(1, 21)])
    assert stats["p95_seconds"] == 19.0
    assert stats["max_seconds"] == 20.0
    assert stats["p95_seconds"] != stats["max_seconds"]


def test_percentile_rejects_empty_and_out_of_range():
    with pytest.raises(ValueError):
        percentile([], 0.95)
    with pytest.raises(ValueError):
        percentile([1.0], 1.5)


# ------------------------------------------------------------ normalization


def test_extract_code_unfenced_is_unchanged():
    assert extract_code("x = 1") == "x = 1"


def test_extract_code_strips_fence_and_leading_prose():
    text = "Here is the fix:\n```python\nx = 1\n```"
    assert extract_code(text) == "x = 1"


def test_extract_code_takes_first_of_multiple_fences():
    text = "```\nfirst\n```\nand\n```\nsecond\n```"
    assert extract_code(text) == "first"


def test_extract_code_handles_fence_without_language_tag():
    assert extract_code("```\nx = 1\n```") == "x = 1"


def test_exact_match_survives_a_fenced_instruct_response():
    """Without extraction this is False for every variant, by construction."""
    assert exact_match("```python\nx = 1\n```", "x = 1")


def test_normalize_code_strips_trailing_space_and_blank_edges():
    assert normalize_code("\n\nx = 1   \n\n") == "x = 1"


def test_sequence_similarity_is_one_for_equivalent_code():
    assert sequence_similarity("```\nx = 1\n```", "x = 1") == pytest.approx(1.0)


# ----------------------------------------------------------------- records


def test_record_rejects_unknown_variant():
    with pytest.raises(ValueError, match="variant must be one of"):
        make_record(variant="fine_tuned")


def test_record_rejects_negative_latency_and_tokens():
    with pytest.raises(ValueError, match="latency_seconds"):
        make_record(latency_seconds=-1.0)
    with pytest.raises(ValueError, match="output_tokens"):
        make_record(output_tokens=-5)


def test_record_rejects_nan_latency():
    with pytest.raises(ValueError, match="latency_seconds"):
        make_record(latency_seconds=float("nan"))


def test_record_requires_memory_metric_when_memory_is_set():
    with pytest.raises(ValueError, match="memory_metric"):
        make_record(peak_memory_bytes=1024)
    make_record(peak_memory_bytes=1024, memory_metric="process_rss")


def test_stopped_early_reflects_the_cap():
    assert make_record(output_tokens=50, max_new_tokens=300).stopped_early
    assert not make_record(output_tokens=300, max_new_tokens=300).stopped_early


def test_from_dict_rejects_unknown_key_instead_of_dropping_it():
    payload = make_record().to_dict() | {"surprise": 1}
    with pytest.raises(ValueError, match="unknown field"):
        BenchmarkRecord.from_dict(payload)


def test_from_dict_names_missing_required_fields():
    payload = make_record().to_dict()
    del payload["example_id"]
    with pytest.raises(ValueError, match="missing required field"):
        BenchmarkRecord.from_dict(payload)


def test_roundtrip_through_jsonl_preserves_none_memory(tmp_path):
    path = tmp_path / "nested" / "records.jsonl"
    written = write_benchmark_jsonl(path, [make_record()])
    assert written.exists()  # parent directory created
    (loaded,) = read_benchmark_jsonl(path)
    assert loaded == make_record()
    assert loaded.peak_memory_bytes is None


def test_read_names_file_and_line_number_on_bad_record(tmp_path):
    path = tmp_path / "records.jsonl"
    path.write_text(
        json.dumps(make_record().to_dict()) + "\n" + json.dumps({"nope": 1}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"records\.jsonl:2"):
        read_benchmark_jsonl(path)


# -------------------------------------------------------------- manifest


def make_manifest(**overrides):
    base = dict(
        git_sha="deadbeef",
        lora_bench_version="0.1.0",
        base_model="Qwen/Qwen2.5-Coder-1.5B-Instruct",
        base_model_revision="2e1fd397ee46e1388853d2af2c993145b0f1098a",
        adapter_path=r"C:\Users\harsh\lora_bench_runs\lora_bench_adapter",
        quant_level="Q4_K_M",
        gguf_converter_commit="434ddbbc0e30522e897670681e503b797c12b7c1",
        gguf_quantizer_version="b10883/91f6a6cf3",
        gpu_name=None,
        gpu_driver_version=None,
        transformers_version="4.57.6",
        peft_version="0.14.0",
        bitsandbytes_version="0.50.2",
        torch_version="2.11.0+cu128",
        split="test",
        subset_size=50,
        max_new_tokens=300,
        greedy=True,
        data_prep_manifest={"dataset_revision": "abc123"},
    )
    base.update(overrides)
    return BenchmarkManifest(**base)


def test_manifest_rejects_blank_required_string():
    with pytest.raises(ValueError, match="git_sha"):
        make_manifest(git_sha="")


def test_manifest_allows_gpu_fields_to_be_none():
    manifest = make_manifest(gpu_name=None, gpu_driver_version=None)
    assert manifest.gpu_name is None
    assert manifest.gpu_driver_version is None


def test_manifest_rejects_blank_gpu_name_but_allows_none():
    with pytest.raises(ValueError, match="gpu_name"):
        make_manifest(gpu_name="   ")
    make_manifest(gpu_name="NVIDIA GeForce RTX 5050 Laptop GPU")


def test_manifest_rejects_bad_split():
    with pytest.raises(ValueError, match="split must be one of"):
        make_manifest(split="all")


def test_manifest_rejects_non_positive_subset_size():
    with pytest.raises(ValueError, match="subset_size"):
        make_manifest(subset_size=0)


def test_manifest_from_dict_rejects_unknown_key():
    payload = make_manifest().to_dict() | {"surprise": 1}
    with pytest.raises(ValueError, match="unknown field"):
        BenchmarkManifest.from_dict(payload)


def test_manifest_from_dict_names_missing_required_fields():
    payload = make_manifest().to_dict()
    del payload["git_sha"]
    with pytest.raises(ValueError, match="missing required field"):
        BenchmarkManifest.from_dict(payload)


def test_manifest_roundtrips_through_json(tmp_path):
    path = tmp_path / "nested" / "benchmark_manifest.json"
    written = write_benchmark_manifest(path, make_manifest())
    assert written.exists()  # parent directory created
    loaded = read_benchmark_manifest(path)
    assert loaded == make_manifest()
    assert loaded.gpu_name is None


def test_manifest_read_names_the_file_on_error(tmp_path):
    path = tmp_path / "benchmark_manifest.json"
    path.write_text(json.dumps({"nope": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="benchmark_manifest.json"):
        read_benchmark_manifest(path)


# --------------------------------------------------------------- summaries


def _paired_records():
    records = []
    for i in range(4):
        example_id = f"ex-{i:04d}"
        records.append(
            make_record(
                example_id=example_id,
                variant="base",
                prediction="wrong" if i < 2 else "x = 1",
                latency_seconds=1.0 + i,
                output_tokens=300,
            )
        )
        records.append(
            make_record(
                example_id=example_id,
                variant="finetuned",
                prediction="x = 1",
                latency_seconds=0.5,
                output_tokens=40,
            )
        )
    return records


def test_summarize_variant_reports_count_alongside_rate():
    rows = summarize_all(_paired_records())
    base = next(r for r in rows if r["variant"] == "base")
    assert base["exact_match_count"] == 2
    assert base["exact_match_rate"] == pytest.approx(0.5)
    assert base["n_examples"] == 4


def test_capped_rate_distinguishes_a_rambling_variant():
    rows = summarize_all(_paired_records())
    base = next(r for r in rows if r["variant"] == "base")
    tuned = next(r for r in rows if r["variant"] == "finetuned")
    assert base["capped_rate"] == 1.0
    assert tuned["capped_rate"] == 0.0


def test_ms_per_output_token_is_reported():
    rows = summarize_all(_paired_records())
    tuned = next(r for r in rows if r["variant"] == "finetuned")
    assert tuned["ms_per_output_token"] == pytest.approx(1000 * 2.0 / 160)


def test_extraction_rate_counts_fenced_predictions():
    records = [
        make_record(example_id="a", prediction="```\nx = 1\n```"),
        make_record(example_id="b", prediction="x = 1"),
    ]
    assert summarize_variant(records)["extraction_rate"] == pytest.approx(0.5)


def test_summarize_variant_refuses_to_mix_memory_instruments():
    records = [
        make_record(example_id="a", peak_memory_bytes=1, memory_metric="process_rss"),
        make_record(
            example_id="b",
            peak_memory_bytes=2,
            memory_metric="torch_max_memory_allocated",
        ),
    ]
    with pytest.raises(ValueError, match="memory instruments"):
        summarize_variant(records)


def test_summarize_variant_rejects_mixed_variants():
    with pytest.raises(ValueError, match="one variant"):
        summarize_variant([make_record(variant="base"), make_record(variant="finetuned")])


def test_validate_comparable_raises_on_different_example_sets():
    records = [
        make_record(example_id="a", variant="base"),
        make_record(example_id="b", variant="base"),
        make_record(example_id="a", variant="finetuned"),
    ]
    with pytest.raises(ValueError, match="different examples"):
        validate_comparable(records)
    with pytest.raises(ValueError):
        summarize_all(records)


def test_allow_partial_flags_the_rows_it_lets_through():
    records = [
        make_record(example_id="a", variant="base"),
        make_record(example_id="b", variant="base"),
        make_record(example_id="a", variant="finetuned"),
    ]
    rows = summarize_all(records, allow_partial=True)
    assert all(row["partial"] for row in rows)
    assert "Partial run" in render_markdown_table(rows)


def test_single_variant_is_trivially_comparable():
    validate_comparable([make_record(example_id="a"), make_record(example_id="b")])


def test_per_variant_hourly_rate_is_honoured():
    rows = summarize_all(_paired_records(), hourly_usd={"base": 1.0, "finetuned": 2.0})
    assert {r["variant"]: r["hourly_usd"] for r in rows} == {
        "base": 1.0,
        "finetuned": 2.0,
    }


# ------------------------------------------------------- pairing & failures


def test_bootstrap_ci_is_deterministic_and_brackets_the_mean():
    values = [1.0, 0.0, 1.0, 1.0, 0.0]
    first = bootstrap_ci(values)
    assert first == bootstrap_ci(values)
    assert first[0] <= sum(values) / len(values) <= first[1]


def test_compare_variants_splits_improved_regressed_unchanged():
    result = compare_variants(_paired_records(), "base", "finetuned")
    assert result["n_paired"] == 4
    assert sorted(result["improved"]) == ["ex-0000", "ex-0001"]
    assert result["regressed"] == []
    assert sorted(result["unchanged"]) == ["ex-0002", "ex-0003"]


def test_compare_variants_rejects_an_unknown_variant():
    with pytest.raises(ValueError, match="variant must be one of"):
        compare_variants(_paired_records(), "base", "nope")


def test_regressions_finds_examples_made_worse():
    records = [
        make_record(example_id="a", variant="base", prediction="x = 1"),
        make_record(example_id="a", variant="finetuned", prediction="totally wrong"),
    ]
    assert regressions(records, "base", "finetuned") == ["a"]


def test_find_failure_cases_groups_by_variant_worst_first():
    records = [
        make_record(example_id="a", prediction="zzzzzzzz"),
        make_record(example_id="b", prediction="x = 2"),
        make_record(example_id="c", variant="finetuned", prediction="qqqqqqqq"),
    ]
    failures = find_failure_cases(records)
    assert set(failures) == {"base", "finetuned"}
    scores = [score for _, score in failures["base"]]
    assert scores == sorted(scores)
    assert all(s < DEFAULT_FAILURE_SIMILARITY_THRESHOLD for s in scores)


def test_find_failure_cases_on_empty_input():
    assert find_failure_cases([]) == {}


# ---------------------------------------------------------------- renderer


def test_render_markdown_table_has_a_row_per_variant():
    table = render_markdown_table(summarize_all(_paired_records()))
    lines = table.splitlines()
    assert lines[0].startswith("| variant |")
    assert sum(1 for line in lines if line.startswith("| base ")) == 1
    assert sum(1 for line in lines if line.startswith("| finetuned ")) == 1


def test_render_markdown_table_warns_on_mixed_memory_instruments():
    rows = [
        summarize_variant([make_record(peak_memory_bytes=1, memory_metric="process_rss")]),
        summarize_variant(
            [
                make_record(
                    variant="finetuned",
                    peak_memory_bytes=2,
                    memory_metric="torch_max_memory_allocated",
                )
            ]
        ),
    ]
    assert "not comparable" in render_markdown_table(rows)


def test_variants_tuple_is_the_documented_three():
    assert VARIANTS == ("base", "finetuned", "quantized")
