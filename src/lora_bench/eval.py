"""Benchmark harness: score and compare model variants on CVE fix-diffs.

Plain CPU Python, stdlib only. It never imports torch, transformers or
llama_cpp -- generation happens in the notebook, which writes records here.
That keeps every number this module computes unit-testable without a GPU.

Design notes worth reading before changing anything:

- Records are keyed by ``example_id``, not ``cve_id``. One CVE spans many
  rows (that is ADR-0004's whole premise), so ``cve_id`` cannot pair a base
  record with its fine-tuned counterpart.
- Predictions are scored *after* ``extract_code``. Qwen2.5-Coder-**Instruct**
  wraps output in markdown fences; scoring raw text would make exact match
  zero by construction for every variant.
- Latency is reported per output token as well as per generation, and the
  rate of generations that hit ``max_new_tokens`` is reported alongside.
  Otherwise the comparison measures which model stops talking, not which
  model is fast.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import random
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from statistics import mean, median
from typing import Any

__all__ = [
    "VARIANTS",
    "DEFAULT_GPU_HOURLY_USD",
    "DEFAULT_FAILURE_SIMILARITY_THRESHOLD",
    "MEMORY_METRICS",
    "BenchmarkRecord",
    "BenchmarkManifest",
    "write_benchmark_manifest",
    "read_benchmark_manifest",
    "percentile",
    "normalize_code",
    "extract_code",
    "exact_match",
    "sequence_similarity",
    "latency_stats",
    "bootstrap_ci",
    "validate_comparable",
    "summarize_variant",
    "summarize_all",
    "compare_variants",
    "find_failure_cases",
    "regressions",
    "render_markdown_table",
    "read_benchmark_jsonl",
    "write_benchmark_jsonl",
]

#: The only legal values of ``BenchmarkRecord.variant``. Validated on
#: construction so a typo ("finetuned" vs "fine_tuned") cannot become a
#: silent fourth row in the comparison table.
VARIANTS = ("base", "finetuned", "quantized")

#: How a record's ``peak_memory_bytes`` was measured. These instruments are
#: NOT interchangeable -- ``torch_max_memory_allocated`` excludes the CUDA
#: context and the caching allocator's reserved pool, so it reads lower than
#: nvidia-smi; ``process_rss`` is whole-process and reads higher.
#: ``summarize_variant`` refuses to average across differing metrics.
MEMORY_METRICS = (
    "torch_max_memory_allocated",
    "torch_max_memory_reserved",
    "process_rss",
)

#: USD per hour for the hardware a variant is priced against.
#:
#: 0.526 is the AWS **on-demand instance**-hour for ``g4dn.xlarge`` in
#: us-east-1 (4 vCPU, 16 GiB RAM, one NVIDIA T4) -- an instance-hour, not a
#: GPU-hour, and one vendor, not "AWS/Azure". Checked against AWS's own EC2
#: pricing page on 2026-08-24.
#:
#: Note this is a *cloud T4* rate. Day 2 actually ran on a local RTX 5050
#: laptop. Pricing a local run at a cloud rate is defensible only if stated,
#: so whichever hardware the report prices, ADR-0007 must name it.
DEFAULT_GPU_HOURLY_USD = 0.526

#: Below this normalized similarity a prediction counts as a failure case.
#: Named rather than buried in a signature so the ADR can cite it by name
#: instead of duplicating the literal.
DEFAULT_FAILURE_SIMILARITY_THRESHOLD = 0.5

_FENCE_RE = re.compile(
    r"```[ \t]*([A-Za-z0-9_+-]*)[ \t]*\r?\n(?P<body>.*?)(?:\r?\n)?```",
    re.DOTALL,
)


def percentile(sorted_values: Sequence[float], p: float) -> float:
    """Nearest-rank percentile of an already-sorted sequence.

    ``p`` is a fraction in [0, 1]. The naive ``values[min(n-1, int(p*n))]``
    form is wrong: for p=0.95 it equals ``max`` for every n <= 20 and is off
    by one rank above that. Benchmark subsets that fit a single GPU session
    are small enough to sit squarely in the broken regime.
    """
    if not sorted_values:
        raise ValueError("percentile() requires a non-empty sequence")
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"p must be within [0, 1], got {p!r}")
    n = len(sorted_values)
    rank = max(1, math.ceil(p * n))
    return sorted_values[min(rank, n) - 1]


def normalize_code(text: str) -> str:
    """Strip trailing whitespace per line and surrounding blank lines."""
    lines = [line.rstrip() for line in text.replace("\r\n", "\n").split("\n")]
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines)


def extract_code(text: str) -> str:
    """Pull code out of a chat model's prose-and-markdown response.

    Returns the first fenced block's body when the text contains a fence
    (dropping any prose before or after it), else the text unchanged. Applied
    identically to every variant, and the raw prediction is kept on the record
    so nothing is lost.
    """
    match = _FENCE_RE.search(text)
    if match is not None:
        return match.group("body")
    return text


def _scored(text: str) -> str:
    return normalize_code(extract_code(text))


def exact_match(prediction: str, reference: str) -> bool:
    return _scored(prediction) == normalize_code(reference)


def sequence_similarity(prediction: str, reference: str) -> float:
    return SequenceMatcher(None, _scored(prediction), normalize_code(reference)).ratio()


@dataclass
class BenchmarkRecord:
    """One generation by one variant on one example."""

    example_id: str
    cve_id: str
    variant: str
    prediction: str
    reference: str
    latency_seconds: float
    input_tokens: int
    output_tokens: int
    max_new_tokens: int
    greedy: bool = True
    peak_memory_bytes: int | None = None
    memory_metric: str | None = None

    def __post_init__(self) -> None:
        for name in ("example_id", "cve_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string, got {value!r}")
        if self.variant not in VARIANTS:
            raise ValueError(f"variant must be one of {list(VARIANTS)}, got {self.variant!r}")
        for name in ("prediction", "reference"):
            if not isinstance(getattr(self, name), str):
                raise ValueError(f"{name} must be a string, got {getattr(self, name)!r}")
        if (
            isinstance(self.latency_seconds, bool)
            or not isinstance(self.latency_seconds, (int, float))
            or not math.isfinite(self.latency_seconds)
            or self.latency_seconds < 0
        ):
            raise ValueError(
                f"latency_seconds must be a finite number >= 0, got {self.latency_seconds!r}"
            )
        for name in ("input_tokens", "output_tokens", "max_new_tokens"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
        if self.max_new_tokens == 0:
            raise ValueError("max_new_tokens must be > 0")
        if not isinstance(self.greedy, bool):
            raise ValueError(f"greedy must be a bool, got {self.greedy!r}")
        if self.peak_memory_bytes is not None:
            if type(self.peak_memory_bytes) is not int or self.peak_memory_bytes < 0:
                raise ValueError(
                    f"peak_memory_bytes must be a non-negative integer or None, "
                    f"got {self.peak_memory_bytes!r}"
                )
            if self.memory_metric not in MEMORY_METRICS:
                raise ValueError(
                    f"memory_metric must be one of {list(MEMORY_METRICS)} when "
                    f"peak_memory_bytes is set, got {self.memory_metric!r}"
                )

    @property
    def stopped_early(self) -> bool:
        """True when generation ended before the cap.

        A variant whose generations are mostly capped has a latency number
        that means something different from one whose aren't.
        """
        return self.output_tokens < self.max_new_tokens

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: Any) -> BenchmarkRecord:
        """Strict constructor: unknown or missing keys raise, never drop.

        Silently dropping unknown keys means a records file written by newer
        code and read by older code loses fields, and the table is computed
        over whatever survived.
        """
        if not isinstance(d, dict):
            raise ValueError(f"record must be a JSON object, got {type(d).__name__}")
        fields = {f.name: f for f in dataclasses.fields(cls)}
        unknown = sorted(set(d) - set(fields))
        if unknown:
            raise ValueError(f"unknown field(s): {unknown}")
        required = sorted(
            name
            for name, f in fields.items()
            if f.default is dataclasses.MISSING
            and f.default_factory is dataclasses.MISSING  # type: ignore[misc]
            and name not in d
        )
        if required:
            raise ValueError(f"missing required field(s): {required}")
        return cls(**d)


@dataclass
class BenchmarkManifest:
    """Full provenance for one benchmark run.

    A comparison table is only as trustworthy as the ability to say exactly
    what produced it. This is deliberately verbose: every field here answers
    a "wait, which version/hardware/subset was this?" question ADR-0007
    would otherwise have to answer in prose, per record.

    Kept torch/transformers-free like the rest of this module -- the
    notebook (which has those libraries loaded) reads their version strings
    and passes them in as plain strings, so this stays importable and
    testable without any of them installed.
    """

    git_sha: str
    lora_bench_version: str
    base_model: str
    base_model_revision: str | None
    adapter_path: str
    quant_level: str
    gguf_converter_commit: str
    gguf_quantizer_version: str
    gpu_name: str | None
    gpu_driver_version: str | None
    transformers_version: str
    peft_version: str
    bitsandbytes_version: str
    torch_version: str
    split: str
    subset_size: int
    max_new_tokens: int
    greedy: bool
    data_prep_manifest: dict[str, Any]

    def __post_init__(self) -> None:
        required_strings = (
            "git_sha",
            "lora_bench_version",
            "base_model",
            "adapter_path",
            "quant_level",
            "gguf_converter_commit",
            "gguf_quantizer_version",
            "transformers_version",
            "peft_version",
            "bitsandbytes_version",
            "torch_version",
            "split",
        )
        for name in required_strings:
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string, got {value!r}")
        for name in ("base_model_revision", "gpu_name", "gpu_driver_version"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name} must be a non-empty string or None, got {value!r}")
        if self.split not in ("train", "val", "test"):
            raise ValueError(f"split must be one of train/val/test, got {self.split!r}")
        for name in ("subset_size", "max_new_tokens"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if not isinstance(self.greedy, bool):
            raise ValueError(f"greedy must be a bool, got {self.greedy!r}")
        if not isinstance(self.data_prep_manifest, dict):
            raise ValueError(
                f"data_prep_manifest must be a dict, got {type(self.data_prep_manifest).__name__}"
            )

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: Any) -> BenchmarkManifest:
        if not isinstance(d, dict):
            raise ValueError(f"manifest must be a JSON object, got {type(d).__name__}")
        fields = {f.name: f for f in dataclasses.fields(cls)}
        unknown = sorted(set(d) - set(fields))
        if unknown:
            raise ValueError(f"unknown field(s): {unknown}")
        required = sorted(
            name
            for name, f in fields.items()
            if f.default is dataclasses.MISSING
            and f.default_factory is dataclasses.MISSING  # type: ignore[misc]
            and name not in d
        )
        if required:
            raise ValueError(f"missing required field(s): {required}")
        return cls(**d)


def write_benchmark_manifest(path: str | Path, manifest: BenchmarkManifest) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(manifest.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return path


def read_benchmark_manifest(path: str | Path) -> BenchmarkManifest:
    path = Path(path)
    try:
        return BenchmarkManifest.from_dict(json.loads(path.read_text(encoding="utf-8")))
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path}: {exc}") from exc


def latency_stats(latencies: Sequence[float]) -> dict[str, float]:
    if not latencies:
        raise ValueError("latency_stats() requires at least one latency")
    ordered = sorted(latencies)
    return {
        "mean_seconds": mean(ordered),
        "median_seconds": median(ordered),
        "p95_seconds": percentile(ordered, 0.95),
        "min_seconds": ordered[0],
        "max_seconds": ordered[-1],
    }


def bootstrap_ci(
    values: Sequence[float],
    *,
    confidence: float = 0.95,
    iterations: int = 2000,
    seed: int = 42,
) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean. Fixed seed, so it is reproducible.

    On a subset small enough to fit one session, a two-example difference is
    several percentage points. Reporting a rate without an interval cannot
    distinguish a regression from noise -- which is what "a quality metric
    that could regress" actually requires.
    """
    if not values:
        raise ValueError("bootstrap_ci() requires at least one value")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be within (0, 1), got {confidence!r}")
    if iterations <= 0:
        raise ValueError(f"iterations must be > 0, got {iterations!r}")
    rng = random.Random(seed)
    n = len(values)
    means = sorted(mean(rng.choices(values, k=n)) for _ in range(iterations))
    tail = (1.0 - confidence) / 2.0
    return (percentile(means, tail), percentile(means, 1.0 - tail))


def validate_comparable(records: Iterable[BenchmarkRecord]) -> None:
    """Raise unless every variant covers the identical set of example_ids.

    Without this a partially-failed run yields a three-row table whose rows
    are computed over three different subsets, each looking complete because
    each carries its own n.
    """
    by_variant: dict[str, set[str]] = {}
    for record in records:
        by_variant.setdefault(record.variant, set()).add(record.example_id)
    if len(by_variant) < 2:
        return
    reference = set().union(*by_variant.values())
    problems = []
    for variant in sorted(by_variant):
        missing = sorted(reference - by_variant[variant])
        if missing:
            shown = ", ".join(missing[:5])
            more = f" (+{len(missing) - 5} more)" if len(missing) > 5 else ""
            problems.append(f"{variant} is missing {len(missing)}: {shown}{more}")
    if problems:
        raise ValueError("variants cover different examples -- " + "; ".join(problems))


def summarize_variant(
    records: Sequence[BenchmarkRecord],
    *,
    hourly_usd: float = DEFAULT_GPU_HOURLY_USD,
) -> dict[str, Any]:
    if not records:
        raise ValueError("summarize_variant() requires at least one record")
    variants = {r.variant for r in records}
    if len(variants) != 1:
        raise ValueError(f"expected records from one variant, got {sorted(variants)}")

    matches = [exact_match(r.prediction, r.reference) for r in records]
    similarities = [sequence_similarity(r.prediction, r.reference) for r in records]
    n = len(records)
    total_output = sum(r.output_tokens for r in records)
    total_seconds = sum(r.latency_seconds for r in records)

    metrics = {r.memory_metric for r in records if r.peak_memory_bytes is not None}
    if len(metrics) > 1:
        raise ValueError(
            f"records mix memory instruments {sorted(metrics)}; refusing to emit "
            "one memory column across them"
        )
    peaks = [r.peak_memory_bytes for r in records if r.peak_memory_bytes is not None]

    tokens_per_second = (total_output / total_seconds) if total_seconds > 0 else None
    ms_per_output_token = (1000.0 * total_seconds / total_output) if total_output > 0 else None
    summary: dict[str, Any] = {
        "variant": records[0].variant,
        "n_examples": n,
        "exact_match_count": sum(matches),
        "exact_match_rate": sum(matches) / n,
        "exact_match_ci95": bootstrap_ci([float(m) for m in matches]),
        "mean_sequence_similarity": mean(similarities),
        "mean_sequence_similarity_ci95": bootstrap_ci(similarities),
        # Fraction whose raw output needed a fence stripped. If this differs
        # sharply across variants that is itself a finding.
        "extraction_rate": sum(1 for r in records if extract_code(r.prediction) != r.prediction)
        / n,
        # Generations that hit the cap. A capped-heavy variant's latency is
        # not comparable to a variant that stops on its own.
        "capped_rate": sum(1 for r in records if not r.stopped_early) / n,
        "mean_input_tokens": mean([r.input_tokens for r in records]),
        "mean_output_tokens": mean([r.output_tokens for r in records]),
        "tokens_per_second": tokens_per_second,
        "ms_per_output_token": ms_per_output_token,
        "memory_metric": (sorted(metrics)[0] if metrics else None),
        "peak_memory_bytes": (max(peaks) if peaks else None),
        "hourly_usd": hourly_usd,
    }
    summary.update(latency_stats([r.latency_seconds for r in records]))
    summary["cost_usd_per_1k_tokens"] = (
        (1000.0 / tokens_per_second / 3600.0) * hourly_usd if tokens_per_second else None
    )
    return summary


def summarize_all(
    records: Iterable[BenchmarkRecord],
    *,
    hourly_usd: float | dict[str, float] = DEFAULT_GPU_HOURLY_USD,
    allow_partial: bool = False,
) -> list[dict[str, Any]]:
    records = list(records)
    grouped: dict[str, list[BenchmarkRecord]] = {}
    for record in records:
        grouped.setdefault(record.variant, []).append(record)

    partial = False
    try:
        validate_comparable(records)
    except ValueError:
        if not allow_partial:
            raise
        partial = True

    rows = []
    for variant in VARIANTS:
        if variant not in grouped:
            continue
        rate = hourly_usd[variant] if isinstance(hourly_usd, dict) else hourly_usd
        row = summarize_variant(grouped[variant], hourly_usd=rate)
        row["partial"] = partial
        rows.append(row)
    return rows


def compare_variants(records: Iterable[BenchmarkRecord], a: str, b: str) -> dict[str, Any]:
    """Paired comparison of two variants over the examples they share."""
    for name in (a, b):
        if name not in VARIANTS:
            raise ValueError(f"variant must be one of {list(VARIANTS)}, got {name!r}")
    by_variant: dict[str, dict[str, BenchmarkRecord]] = {a: {}, b: {}}
    for record in records:
        if record.variant in by_variant:
            by_variant[record.variant][record.example_id] = record
    shared = sorted(set(by_variant[a]) & set(by_variant[b]))
    improved, regressed, unchanged = [], [], []
    for example_id in shared:
        ra, rb = by_variant[a][example_id], by_variant[b][example_id]
        sa = sequence_similarity(ra.prediction, ra.reference)
        sb = sequence_similarity(rb.prediction, rb.reference)
        if sb > sa:
            improved.append(example_id)
        elif sb < sa:
            regressed.append(example_id)
        else:
            unchanged.append(example_id)
    return {
        "baseline": a,
        "candidate": b,
        "n_paired": len(shared),
        "improved": improved,
        "regressed": regressed,
        "unchanged": unchanged,
    }


def find_failure_cases(
    records: Iterable[BenchmarkRecord],
    similarity_threshold: float = DEFAULT_FAILURE_SIMILARITY_THRESHOLD,
) -> dict[str, list[tuple[str, float]]]:
    """Worst-scoring examples per variant, ascending so the worst lead."""
    grouped: dict[str, list[tuple[str, float]]] = {}
    for record in records:
        score = sequence_similarity(record.prediction, record.reference)
        if score < similarity_threshold:
            grouped.setdefault(record.variant, []).append((record.example_id, score))
    return {v: sorted(items, key=lambda t: t[1]) for v, items in grouped.items()}


def regressions(records: Iterable[BenchmarkRecord], baseline: str, candidate: str) -> list[str]:
    """Examples the candidate scored worse on than the baseline."""
    return compare_variants(records, baseline, candidate)["regressed"]


def _fmt(value: Any, spec: str = "") -> str:
    if value is None:
        return "n/a"
    return format(value, spec)


def render_markdown_table(rows: Sequence[dict[str, Any]]) -> str:
    """Render summary rows as a markdown table, ready to paste into README.

    Exists so the deliverable is never produced by retyping numbers off a
    printed dict.
    """
    header = (
        "| variant | n | exact match | mean similarity | mean latency (s) | "
        "p95 (s) | ms/output tok | capped | peak mem | cost /1k tok |"
    )
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines = [header, sep]
    for row in rows:
        lo, hi = row["exact_match_ci95"]
        mem = row["peak_memory_bytes"]
        mem_str = "n/a" if mem is None else f"{mem / 1024**3:.2f} GiB"
        lines.append(
            f"| {row['variant']} | {row['n_examples']} "
            f"| {row['exact_match_count']}/{row['n_examples']} "
            f"({row['exact_match_rate']:.1%}, CI {lo:.1%}–{hi:.1%}) "
            f"| {row['mean_sequence_similarity']:.3f} "
            f"| {row['mean_seconds']:.2f} | {row['p95_seconds']:.2f} "
            f"| {_fmt(row['ms_per_output_token'], '.1f')} "
            f"| {row['capped_rate']:.0%} | {mem_str} "
            f"| {_fmt(row['cost_usd_per_1k_tokens'], '.5f')} |"
        )
    if rows and rows[0].get("partial"):
        lines.append("")
        lines.append(
            "> **Partial run.** Variants do not cover identical examples; "
            "rows are not strictly comparable."
        )
    if rows:
        metrics = {r["memory_metric"] for r in rows if r["memory_metric"]}
        if len(metrics) > 1:
            lines.append("")
            lines.append(
                "> **Memory measured with different instruments across rows "
                f"({', '.join(sorted(metrics))}); the column is not comparable.**"
            )
    return "\n".join(lines)


def read_benchmark_jsonl(path: str | Path) -> list[BenchmarkRecord]:
    """Read records, naming the file and 1-based line number on any error."""
    path = Path(path)
    records = []
    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(BenchmarkRecord.from_dict(json.loads(line)))
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                raise ValueError(f"{path}:{lineno}: {exc}") from exc
    return records


def write_benchmark_jsonl(path: str | Path, records: Iterable[BenchmarkRecord]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
    return path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m lora_bench.eval",
        description="Render the variant comparison table from a benchmark records file.",
    )
    parser.add_argument("records", type=Path, help="path to benchmark_records.jsonl")
    parser.add_argument(
        "--hourly-usd",
        type=float,
        default=DEFAULT_GPU_HOURLY_USD,
        help=f"hardware rate priced per hour (default {DEFAULT_GPU_HOURLY_USD})",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="summarize even when variants cover different examples (flagged in output)",
    )
    args = parser.parse_args(argv)

    records = read_benchmark_jsonl(args.records)
    if not records:
        parser.error(f"{args.records} contains no records")
    rows = summarize_all(records, hourly_usd=args.hourly_usd, allow_partial=args.allow_partial)
    print(render_markdown_table(rows))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
