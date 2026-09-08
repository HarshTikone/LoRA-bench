"""Typed config for the LoRA Bench pipeline.

One YAML file (see configs/default.yaml) drives data prep, fine-tuning,
quantization and the benchmark, so config shape is defined once here rather
than re-parsed ad hoc in each script.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

_EPS = 1e-6

# Chars-per-token estimate used only to validate that
# DataConfig.max_combined_chars can't blow ModelConfig.max_seq_len in the
# worst case. This is a TYPICAL-case heuristic, not a hard conservative
# bound: scripts/token_budget.py measured a real training split's median
# tokens/char comfortably better than this 3.0 estimate, but its worst
# example (1,223 tokens against a ~2,900-char nominal cap) implied a real
# worst-case ratio around 2.37 chars/token -- denser than 3.0, i.e. the
# tail can and does breach this constant (minified-looking code, dense
# low-level syntax, and long identifier/hex/base64 literals all tokenize
# below 3 chars/token, and are all plausible in a CVE fix-diff corpus).
# A genuinely conservative bound would LOWER this constant (fewer assumed
# chars per token -> Config.__post_init__ computes a higher worst-case
# token count for the same char budget -> stricter check), not raise it.
# It's left at 3.0 here rather than re-derived, because doing that
# honestly means re-running token_budget.py against a live tokenizer and a
# fresh dataset pull to measure the new margin, not just picking a smaller
# number -- and this repo-side stage deliberately doesn't carry that
# dependency. See ADR-0003 for the full measurement and the corrected
# causal explanation (the residual comes from the tail being worse than
# assumed, not the median being better, which an earlier version of that
# ADR got backwards). Treat scripts/token_budget.py's actual output as
# authoritative over this constant, not the other way around.
CHARS_PER_TOKEN_ESTIMATE = 3.0

# Rough pad (in characters) for INSTRUCTION_TEMPLATE's fixed text plus
# chat-template role markers/special tokens, none of which are counted by
# max_combined_chars (which only covers the code fields). Not measured --
# same caveat as CHARS_PER_TOKEN_ESTIMATE above.
INSTRUCTION_OVERHEAD_CHARS_ESTIMATE = 300


@dataclass
class DataConfig:
    """Controls dataset sourcing, filtering, and splitting."""

    dataset_name: str = "hitoshura25/cvefixes"
    dataset_split: str = "train"

    # Pinned to a specific commit SHA of the dataset repo (resolved via
    # HfApi().dataset_info(...).sha on 2026-08-22), not left to follow the
    # branch head. hitoshura25/cvefixes is a third-party mirror ADR-0002
    # already flags as able to silently diverge from the CVEfixes source --
    # without a pin, the inputs behind any reported comparison number could
    # change under it, which is indefensible for a project whose whole
    # point is a comparison table. See ADR-0002's amendment.
    revision: str = "d4f5c4ea65329d9ccbb8a3b3149e5d06eda5edb2"

    # Language allowlist. Chosen from a live scan of the source dataset
    # (see ADR.md ADR-0002): these six cover the bulk of non-noise rows
    # (PHP/C dominate, Python/JS/Go/C++/Java each have hundreds+) while
    # excluding "Other"/"Unknown"/"JSON"/"Markdown" buckets that aren't code.
    languages: list[str] = field(
        default_factory=lambda: ["Python", "C", "C++", "JavaScript", "Java", "Go"]
    )

    # Length bounds in characters, applied to both vulnerable_code and
    # fixed_code independently. The live scan found empty code fields and at
    # least one ~55MB outlier row, so both bounds are load-bearing, not
    # cosmetic — without max_chars a single row can blow the token/time
    # budget of a T4 Colab session. Note that under the *default* config,
    # max_combined_chars (below) is the actual binding constraint on length
    # for realistic pairs, since it's tighter than 2x max_chars; max_chars
    # still matters as an independent per-field ceiling if someone raises
    # max_combined_chars without revisiting this value. See ADR-0003.
    min_chars: int = 20
    max_chars: int = 4000

    # Cap on vulnerable_code + fixed_code combined, checked *in addition to*
    # the independent max_chars bound above. max_chars alone doesn't bound
    # what a training example actually costs in tokens: it's applied per
    # field, so two fields each just under max_chars can combine into ~2x
    # that — which is exactly the bug ADR-0003 documents (max_chars=4000
    # per field vs. model.max_seq_len=1024 tokens: a worst-case pair could
    # need ~2,400-2,700 tokens, truncating the *output* since tokenizers
    # truncate from the right, i.e. teaching the model to emit a fix that
    # stops mid-token). Config.__post_init__ enforces that this value can't
    # exceed what model.max_seq_len can plausibly hold; see ADR-0003 for why
    # this field exists instead of raising max_seq_len or halving max_chars.
    max_combined_chars: int = 2600

    # Cap on total examples kept after filtering, so the Day 2 fine-tune has
    # a predictable, bounded run time on a free-tier T4 session. None means
    # no cap. Revisit once Day 2 has real wall-clock numbers.
    max_examples: int | None = 3000

    # Drop pairs where vulnerable_code == fixed_code after stripping
    # whitespace (no-op diffs; ~7% of a 3k-row scan). These teach the model
    # nothing about fixing anything.
    drop_noop_pairs: bool = True

    train_ratio: float = 0.8
    val_ratio: float = 0.1
    test_ratio: float = 0.1
    seed: int = 42

    def __post_init__(self) -> None:
        for name in ("dataset_name", "dataset_split", "revision"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string, got {value!r}")
        if not isinstance(self.languages, list) or not self.languages:
            raise ValueError("languages must be a non-empty list of non-empty strings")
        if any(not isinstance(v, str) or not v.strip() for v in self.languages):
            raise ValueError("languages must contain only non-empty strings")
        for name in ("min_chars", "max_chars", "max_combined_chars", "seed"):
            value = getattr(self, name)
            if type(value) is not int:
                raise ValueError(f"{name} must be an integer, got {value!r}")
        if self.max_examples is not None and type(self.max_examples) is not int:
            raise ValueError(f"max_examples must be an integer or null, got {self.max_examples!r}")
        if not isinstance(self.drop_noop_pairs, bool):
            raise ValueError(f"drop_noop_pairs must be a boolean, got {self.drop_noop_pairs!r}")
        if self.min_chars < 0:
            raise ValueError(f"min_chars must be >= 0, got {self.min_chars}")
        if self.max_chars <= self.min_chars:
            raise ValueError(f"max_chars ({self.max_chars}) must be > min_chars ({self.min_chars})")
        if self.max_examples is not None and self.max_examples <= 0:
            raise ValueError(f"max_examples must be > 0 or null, got {self.max_examples}")
        if self.max_combined_chars < 2 * self.min_chars:
            raise ValueError(
                f"max_combined_chars ({self.max_combined_chars}) must be >= 2 * min_chars "
                f"({2 * self.min_chars}) — otherwise no pair of fields could ever pass "
                "both the per-field min_chars check and the combined-length check."
            )
        for name in ("train_ratio", "val_ratio", "test_ratio"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"{name} must be a finite number, got {value!r}")
        ratio_sum = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(ratio_sum - 1.0) > _EPS:
            raise ValueError(
                "train_ratio + val_ratio + test_ratio must sum to 1.0, "
                f"got {ratio_sum} ({self.train_ratio}, {self.val_ratio}, {self.test_ratio})"
            )
        for name in ("train_ratio", "val_ratio", "test_ratio"):
            v = getattr(self, name)
            if not (0.0 <= v <= 1.0):
                raise ValueError(f"{name} must be within [0, 1], got {v}")


@dataclass
class ModelConfig:
    """Base model for Day 2 fine-tuning. See ADR-0001 for why this model."""

    # Qwen2.5-Coder-1.5B-Instruct: Apache-2.0 (no gated-license approval
    # flow to break a one-shot Colab run), code-pretrained (relevant prior
    # for reading/writing diffs), and small enough that QLoRA fine-tuning
    # and later GGUF conversion both fit comfortably in a free T4 session.
    base_model: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    max_seq_len: int = 1024

    def __post_init__(self) -> None:
        if not isinstance(self.base_model, str) or not self.base_model.strip():
            raise ValueError(f"base_model must be a non-empty string, got {self.base_model!r}")
        if type(self.max_seq_len) is not int or self.max_seq_len <= 0:
            raise ValueError(f"max_seq_len must be a positive integer, got {self.max_seq_len!r}")


@dataclass
class LoRAConfig:
    """Shipped LoRA hyperparameters.

    Rank and alpha come from the Day 2 sweep (r=8/16/32, alpha = 2*r),
    which selected r=32 / alpha=64 by lowest finite completion-only
    validation loss *within that run*. Those eval losses are not
    comparable to the earlier Colab T4 figures (eval batch 1 vs 8;
    Hugging Face averages unweighted per-eval-batch losses). Dropout
    and target modules were not swept.
    """

    r: int = 32
    alpha: int = 64
    dropout: float = 0.05
    target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"]
    )

    def __post_init__(self) -> None:
        if type(self.r) is not int:
            raise ValueError(f"r (LoRA rank) must be an integer, got {self.r!r}")
        if type(self.alpha) is not int:
            raise ValueError(f"alpha must be an integer, got {self.alpha!r}")
        if (
            isinstance(self.dropout, bool)
            or not isinstance(self.dropout, (int, float))
            or not math.isfinite(self.dropout)
        ):
            raise ValueError(f"dropout must be a finite number, got {self.dropout!r}")
        if not isinstance(self.target_modules, list) or not self.target_modules:
            raise ValueError("target_modules must be a non-empty list of non-empty strings")
        if any(not isinstance(v, str) or not v.strip() for v in self.target_modules):
            raise ValueError("target_modules must contain only non-empty strings")
        if self.r <= 0:
            raise ValueError(f"r (LoRA rank) must be > 0, got {self.r}")
        if self.alpha <= 0:
            raise ValueError(f"alpha must be > 0, got {self.alpha}")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be within [0, 1), got {self.dropout}")


@dataclass
class EvalConfig:
    """Day 3 benchmark settings. See ADR-0007.

    The benchmark runs on ``test.jsonl``, never ``val.jsonl``: val selects
    the checkpoint (``load_best_model_at_end`` / ``metric_for_best_model``),
    so scoring on it would hand the fine-tuned variant an advantage the base
    and quantized variants do not get. test is the only split untouched by
    both training and selection.
    """

    split: str = "test"
    # A deterministic first-N, not "whatever fits": three variants x N
    # examples x up to max_new_tokens is a real time budget, so N is a
    # decision that gets recorded in the benchmark manifest.
    subset_size: int = 50
    max_new_tokens: int = 300
    # Greedy at benchmark time, matching the notebook's qualitative check.
    # Recorded on every record rather than assumed.
    greedy: bool = True
    # USD/hour for the hardware the cost column prices. See
    # eval.DEFAULT_GPU_HOURLY_USD for what this figure is and is not.
    gpu_hourly_usd: float = 0.526
    failure_similarity_threshold: float = 0.5

    def __post_init__(self) -> None:
        if self.split not in ("train", "val", "test"):
            raise ValueError(f"split must be one of train/val/test, got {self.split!r}")
        for name in ("subset_size", "max_new_tokens"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if not isinstance(self.greedy, bool):
            raise ValueError(f"greedy must be a bool, got {self.greedy!r}")
        for name in ("gpu_hourly_usd", "failure_similarity_threshold"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"{name} must be a finite number, got {value!r}")
        if self.gpu_hourly_usd < 0:
            raise ValueError(f"gpu_hourly_usd must be >= 0, got {self.gpu_hourly_usd}")
        if not (0.0 <= self.failure_similarity_threshold <= 1.0):
            raise ValueError(
                "failure_similarity_threshold must be within [0, 1], "
                f"got {self.failure_similarity_threshold}"
            )


@dataclass
class QuantConfig:
    """Day 3 quantization settings. See ADR-0006.

    ``merge_dtype`` is not a formality: the adapter was trained against
    NF4-dequantized weights, and merging it into an fp16 base is the step
    where a "quantized model" could quietly stop being the model that was
    fine-tuned.
    """

    method: str = "gguf"
    level: str = "Q4_K_M"
    merge_dtype: str = "float16"
    # Number of layers offloaded to the GPU by llama.cpp. -1 means all.
    # A silent fall back to CPU turns the comparison table into a
    # CPU-vs-GPU measurement wearing a quantization label, so the notebook
    # asserts the accepted value at runtime rather than trusting this.
    n_gpu_layers: int = -1

    def __post_init__(self) -> None:
        if self.method not in ("gguf", "awq"):
            raise ValueError(f"method must be gguf or awq, got {self.method!r}")
        for name in ("level", "merge_dtype"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string, got {value!r}")
        if type(self.n_gpu_layers) is not int or self.n_gpu_layers < -1:
            raise ValueError(f"n_gpu_layers must be an integer >= -1, got {self.n_gpu_layers!r}")


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    quant: QuantConfig = field(default_factory=QuantConfig)

    def __post_init__(self) -> None:
        """Cross-section invariant: data.max_combined_chars must plausibly
        fit within model.max_seq_len, per a TYPICAL-case chars/token
        heuristic (CHARS_PER_TOKEN_ESTIMATE) -- not a hard guarantee. See
        that constant's comment and ADR-0003: scripts/token_budget.py's
        real measurement shows this heuristic's tail can still be denser
        than assumed, so passing this check is necessary, not sufficient,
        evidence that every example will fit.

        Neither DataConfig nor ModelConfig alone can validate this (it spans
        both sections), and nothing did before ADR-0003 — max_chars=4000
        (applied independently per field) and max_seq_len=1024 shipped
        together despite a worst-case pair needing roughly 2.5x the token
        budget. Since a tokenizer truncates from the right, that silently
        truncated the *output* (the fixed code, i.e. the training label),
        not just the input.
        """
        worst_case_chars = self.data.max_combined_chars + INSTRUCTION_OVERHEAD_CHARS_ESTIMATE
        worst_case_tokens = worst_case_chars / CHARS_PER_TOKEN_ESTIMATE
        if worst_case_tokens > self.model.max_seq_len:
            raise ValueError(
                f"data.max_combined_chars ({self.data.max_combined_chars}) plus the "
                f"instruction overhead estimate ({INSTRUCTION_OVERHEAD_CHARS_ESTIMATE} "
                f"chars) could need ~{worst_case_tokens:.0f} tokens in the worst case "
                f"(at a TYPICAL-case, not guaranteed-conservative, "
                f"{CHARS_PER_TOKEN_ESTIMATE} chars/token estimate -- see "
                "CHARS_PER_TOKEN_ESTIMATE's comment and ADR-0003), which "
                f"exceeds model.max_seq_len ({self.model.max_seq_len}). Raise "
                "max_seq_len, lower data.max_combined_chars, or run "
                "scripts/token_budget.py for the real measured distribution before "
                "deciding which. See ADR-0003."
            )


def _build_section(cls: type, raw: Mapping[str, Any] | None) -> Any:
    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"{cls.__name__} section must be a mapping, got {type(raw).__name__}")
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} field(s): {sorted(unknown)}")
    return cls(**dict(raw))


def load_config(path: str | Path) -> Config:
    """Load and validate a Config from a YAML file.

    Raises ValueError (via each section's __post_init__, or for unknown
    keys) on anything malformed, rather than silently accepting it.
    """
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"Config root must be a mapping, got {type(raw).__name__}")

    known_sections = {"data", "model", "lora", "eval", "quant"}
    unknown_sections = set(raw) - known_sections
    if unknown_sections:
        raise ValueError(f"Unknown config section(s): {sorted(unknown_sections)}")

    return Config(
        data=_build_section(DataConfig, raw.get("data")),
        model=_build_section(ModelConfig, raw.get("model")),
        lora=_build_section(LoRAConfig, raw.get("lora")),
        eval=_build_section(EvalConfig, raw.get("eval")),
        quant=_build_section(QuantConfig, raw.get("quant")),
    )
