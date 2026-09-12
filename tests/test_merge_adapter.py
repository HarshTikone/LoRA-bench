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

from merge_adapter import (  # noqa: E402
    build_parser,
    normalize_tokenizer_config,
    resolve_base_model,
)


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


# ---------------------------------------- tokenizer_config cross-version fix


def _write_config(tmp_path: Path, payload: dict) -> Path:
    path = tmp_path / "tokenizer_config.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_renames_transformers5_list_key_for_transformers4(tmp_path):
    """transformers 5 writes extra_special_tokens as a list; 4.x expects a
    dict there and dies with "'list' object has no attribute 'keys'".
    convert_hf_to_gguf.py pins 4.57.6, so the merge output must use the
    list-typed key both versions understand."""
    path = _write_config(
        tmp_path, {"extra_special_tokens": ["<|im_end|>"], "model_max_length": 32768}
    )
    assert normalize_tokenizer_config(tmp_path) is True
    result = json.loads(path.read_text(encoding="utf-8"))
    assert result["additional_special_tokens"] == ["<|im_end|>"]
    assert "extra_special_tokens" not in result
    assert result["model_max_length"] == 32768  # nothing else touched


def test_leaves_a_dict_valued_key_alone(tmp_path):
    """A dict is what 4.x expects; only the list form is the problem."""
    _write_config(tmp_path, {"extra_special_tokens": {"a": "<a>"}})
    assert normalize_tokenizer_config(tmp_path) is False


def test_does_not_clobber_an_existing_additional_special_tokens(tmp_path):
    path = _write_config(
        tmp_path,
        {"extra_special_tokens": ["<new>"], "additional_special_tokens": ["<original>"]},
    )
    assert normalize_tokenizer_config(tmp_path) is True
    result = json.loads(path.read_text(encoding="utf-8"))
    assert result["additional_special_tokens"] == ["<original>"]
    assert "extra_special_tokens" not in result


def test_is_a_noop_when_the_key_is_absent(tmp_path):
    _write_config(tmp_path, {"model_max_length": 32768})
    assert normalize_tokenizer_config(tmp_path) is False


def test_is_a_noop_when_there_is_no_config(tmp_path):
    assert normalize_tokenizer_config(tmp_path) is False
