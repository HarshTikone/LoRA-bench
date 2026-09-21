"""Generate an evidence-backed benchmark report from saved run artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path

from lora_bench.eval import (
    DEFAULT_FAILURE_SIMILARITY_THRESHOLD,
    DEFAULT_GPU_HOURLY_USD,
    VARIANTS,
    BenchmarkManifest,
    BenchmarkRecord,
    compare_variants,
    find_failure_cases,
    read_benchmark_jsonl,
    read_benchmark_manifest,
    render_markdown_table,
    summarize_all,
    validate_comparable,
)


def render_report(
    records: list[BenchmarkRecord],
    manifest: BenchmarkManifest,
    *,
    hourly_usd: float | dict[str, float] = DEFAULT_GPU_HOURLY_USD,
    failure_threshold: float = DEFAULT_FAILURE_SIMILARITY_THRESHOLD,
) -> str:
    """Refuse incomplete runs; never turn a partial run into a final report."""
    if not 0 <= failure_threshold <= 1:
        raise ValueError("failure_threshold must be within [0, 1]")
    variants = {record.variant for record in records}
    if variants != set(VARIANTS):
        raise ValueError(f"expected all three variants, got {sorted(variants)}")
    validate_comparable(records)
    references: dict[str, tuple[str, str]] = {}
    for record in records:
        expected = references.setdefault(record.example_id, (record.cve_id, record.reference))
        if (record.cve_id, record.reference) != expected:
            raise ValueError(f"reference disagrees across variants for {record.example_id}")
    for variant in VARIANTS:
        subset = [record for record in records if record.variant == variant]
        ids = [record.example_id for record in subset]
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate example_id in {variant} records")
        if len(ids) != manifest.subset_size:
            raise ValueError(
                f"{variant} has {len(ids)} records but manifest expects {manifest.subset_size}"
            )
        if any(record.max_new_tokens != manifest.max_new_tokens for record in subset):
            raise ValueError(f"{variant} max_new_tokens disagrees with manifest")
        if any(record.greedy != manifest.greedy for record in subset):
            raise ValueError(f"{variant} decoding disagrees with manifest")
    if manifest.split != "test":
        raise ValueError("final report must use the held-out test split")

    rows = summarize_all(records, hourly_usd=hourly_usd)
    failures = find_failure_cases(records, similarity_threshold=failure_threshold)
    lines = [
        "# LoRA Bench — benchmark report",
        "",
        f"Run commit: `{manifest.git_sha}`. Held-out split: `{manifest.split}`; "
        f"{manifest.subset_size} paired examples; greedy={manifest.greedy}; "
        f"maximum {manifest.max_new_tokens} new tokens.",
        "",
        render_markdown_table(rows),
        "",
        "Exact match and sequence similarity compare extracted code with the reference; "
        "they are not functional-correctness or security tests. Confidence intervals are "
        "bootstrap intervals over this sample. Capped generations can distort latency "
        "comparisons. Cost is an estimate based on the supplied hourly rates, not a bill.",
        "",
        "## Paired quality changes",
        "",
    ]
    for baseline, candidate in (("base", "finetuned"), ("finetuned", "quantized")):
        comparison = compare_variants(records, baseline, candidate)
        lines.append(
            f"- {baseline} → {candidate}: {len(comparison['improved'])} improved, "
            f"{len(comparison['regressed'])} regressed, "
            f"{len(comparison['unchanged'])} unchanged."
        )
    lines += ["", f"## Failure cases (similarity < {failure_threshold:g})", ""]
    for variant in VARIANTS:
        worst = failures.get(variant, [])[:5]
        if worst:
            lines.append(
                f"- {variant}: "
                + ", ".join(f"`{example_id}` ({score:.3f})" for example_id, score in worst)
            )
        else:
            lines.append(f"- {variant}: none below threshold in this sample.")
    lines += [
        "",
        "## Interpretation limits",
        "",
        "- The quantized artifact may include merge drift in addition to quantization loss; "
        "consult the merge-fidelity check before attributing its quality difference.",
        "- Compare latency, memory, and cost only with the hardware and measurement "
        "instruments recorded for each variant. Mixed hardware is not a controlled "
        "speed comparison.",
        "- Inspect the saved predictions for the listed failure IDs before making any "
        "claim about why a fix failed.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hourly-usd", type=float, default=DEFAULT_GPU_HOURLY_USD)
    args = parser.parse_args()
    report = render_report(
        read_benchmark_jsonl(args.records),
        read_benchmark_manifest(args.manifest),
        hourly_usd=args.hourly_usd,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report, encoding="utf-8")
    print(args.out)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
