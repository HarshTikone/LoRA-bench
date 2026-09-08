"""CLI-level tests for scripts/merge_adapter.py.

The module keeps torch/peft imports inside main() precisely so this file can
run in a plain CPU environment, which is the repo's standing rule for
everything importable outside the notebook.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from merge_adapter import build_parser, resolve_base_model  # noqa: E402


def test_parser_requires_adapter_and_out_dir():
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


def test_parser_defaults_match_quant_config():
    args = build_parser().parse_args(["--adapter", "a", "--out-dir", "b"])
    assert args.dtype == "float16"
    assert args.device == "cpu"  # deliberately not the GPU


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
