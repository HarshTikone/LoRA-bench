"""CLI-level tests for scripts/verify_merge.py.

torch/peft/transformers/datasets imports stay inside main() precisely so this
file can run in a plain CPU environment, matching test_merge_adapter.py.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from verify_merge import build_parser, resolve_base_model  # noqa: E402


def test_parser_requires_adapter_and_merged():
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


def test_parser_defaults():
    args = build_parser().parse_args(["--adapter", "a", "--merged", "m"])
    assert args.eval_batch_size == 1  # matches the training run's low-VRAM eval setting
    assert args.limit is None  # full val split by default
    assert args.config == Path("configs/default.yaml")
    assert args.val_path == Path("data/processed/val.jsonl")
    assert args.device is None  # auto-detect: cuda if available, else cpu


def test_device_is_settable():
    args = build_parser().parse_args(["--adapter", "a", "--merged", "m", "--device", "cpu"])
    assert args.device == "cpu"


def test_limit_and_out_json_are_settable():
    args = build_parser().parse_args(
        ["--adapter", "a", "--merged", "m", "--limit", "16", "--out-json", "out.json"]
    )
    assert args.limit == 16
    assert args.out_json == Path("out.json")


def test_resolve_base_model_reads_the_adapter_config(tmp_path):
    (tmp_path / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "Qwen/Qwen2.5-Coder-1.5B-Instruct"}),
        encoding="utf-8",
    )
    assert resolve_base_model(tmp_path, None) == "Qwen/Qwen2.5-Coder-1.5B-Instruct"


def test_explicit_override_wins_over_the_config(tmp_path):
    (tmp_path / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "from/config"}), encoding="utf-8"
    )
    assert resolve_base_model(tmp_path, "from/flag") == "from/flag"


def test_missing_adapter_config_names_the_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="adapter_config.json"):
        resolve_base_model(tmp_path, None)


def test_config_without_a_base_model_raises(tmp_path):
    (tmp_path / "adapter_config.json").write_text(json.dumps({}), encoding="utf-8")
    with pytest.raises(ValueError, match="base_model_name_or_path"):
        resolve_base_model(tmp_path, None)
