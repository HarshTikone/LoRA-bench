"""Record shapes used across the data-prep pipeline.

Two shapes matter here:

- The *raw* record: whatever `datasets.load_dataset("hitoshura25/cvefixes")`
  hands back per row. It's a plain dict; we don't wrap it in a class because
  it's untrusted/messy input (see cvefixes.clean_record) and we only read a
  fixed subset of its fields. RAW_FIELDS documents that subset, and
  cvefixes.load_raw_dataset validates the first row against it, so a schema
  change upstream raises immediately instead of silently dropping every row.
- FixDiffExample: the cleaned, instruction-tuning-ready record this
  pipeline produces, and what Day 2's fine-tuning step consumes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

# Fields this pipeline reads from a raw hitoshura25/cvefixes row. Confirmed
# against live rows on 2026-08-22 (see ADR-0002). Not exhaustive of the
# dataset's columns — only what clean_record() actually uses.
RAW_FIELDS = (
    "cve_id",
    "cve_description",
    "cwe_id",
    "cwe_name",
    "severity",
    "language",
    "repo_url",
    "hash",
    "vulnerable_code",
    "fixed_code",
    "diff_with_context",
)


@dataclass(frozen=True)
class FixDiffExample:
    """One cleaned CVE-fix instruction-tuning example."""

    # Stable, deterministic identity for ONE example. cve_id cannot serve
    # this purpose: one CVE routinely spans several changed-file rows (that
    # is ADR-0004's whole premise), so it identifies a group, not a row.
    # Day 3's benchmark needs a per-row key to pair a base record with its
    # fine-tuned counterpart and answer "did fine-tuning fix THIS example".
    # Derived from cvefixes._record_fingerprint, which already computes a
    # sha256 over identifiers + language + both code fields + diff, and
    # which dedup uses -- so uniqueness across a cleaned split is guaranteed
    # by construction, and the value is stable across runs for a pinned
    # dataset revision.
    example_id: str

    cve_id: str
    cwe_id: str
    cwe_name: str
    severity: str  # normalized to "LOW" | "MEDIUM" | "HIGH" | "CRITICAL" | "UNKNOWN"
    language: str
    repo_url: str
    commit_hash: str

    instruction: str
    input: str  # vulnerable code
    output: str  # fixed code
    diff: str  # unified diff, kept for reporting/failure-case review, not training input

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> FixDiffExample:
        """Strict: unknown or missing keys raise rather than being dropped.

        Silently dropping keys means a file written by newer code and read
        by older code loses fields with no signal, which is the failure Day
        1 already decided this pipeline must not have.
        """
        known = set(cls.__dataclass_fields__)
        unknown = sorted(set(d) - known)
        if unknown:
            raise ValueError(f"unknown FixDiffExample field(s): {unknown}")
        missing = sorted(known - set(d))
        if missing:
            hint = ""
            if missing == ["example_id"]:
                hint = (
                    " -- this file predates example_id; re-run data prep "
                    "(python -m lora_bench.data.cvefixes) to regenerate it. "
                    "The dataset revision is pinned, so the content is "
                    "reproduced identically."
                )
            raise ValueError(f"missing FixDiffExample field(s): {missing}{hint}")
        return cls(**d)
