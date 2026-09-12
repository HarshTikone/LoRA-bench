"""Merge a trained LoRA adapter into an fp16 base model, on CPU.

Stage 1 of the Day 3 quantization path: GGUF conversion takes a full HF
model directory, not a base model plus a PEFT adapter, so the adapter has to
be merged and saved at fp16 first.

Two deliberate choices:

- **CPU, not GPU.** An fp16 1.5B is ~3.1 GB. The merge is not compute-bound,
  and on an 8 GiB card that memory competes with nothing worth competing for.
- **The precision caveat is real.** The adapter was trained against
  NF4-*dequantized* weights; merging it into a true fp16 base is not the same
  arithmetic. This is the step where a "quantized model" can quietly stop
  being the model that was fine-tuned. Verify rather than assume -- see
  --verify-note below and ADR-0006.

torch/peft/transformers are imported inside main() so this module stays
importable (and its CLI testable) in a plain CPU environment without them.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

VERIFY_NOTE = """
Next: verify the merge did not drift.

You have a number to check against -- the fine-tuned model's best validation
loss. Re-run validation on this merged fp16 model over the SAME val split at
per_device_eval_batch_size=1 and compare.

  within a few thousandths -> merge is faithful; record both numbers in ADR-0006
  materially worse        -> the drift is real; report it as a property of the
                             quantized row rather than hiding it

Either outcome is publishable. Not measuring it is not.
"""


def normalize_tokenizer_config(out_dir: Path) -> bool:
    """Make the saved tokenizer_config.json readable by transformers 4.x.

    transformers 5.x writes special tokens under ``extra_special_tokens``.
    In 4.x that key is a *dict*, so a 5.x-written **list** makes 4.x code
    fail with ``AttributeError: 'list' object has no attribute 'keys'``.

    This matters because llama.cpp's own
    ``requirements-convert_hf_to_gguf.txt`` pins ``transformers==4.57.6`` --
    so the merge and the GGUF conversion are, by construction, run under
    different major versions of the library. The base model's original
    config uses ``additional_special_tokens``, which is list-typed and
    understood by both.

    Renaming is metadata-only: no weights, no vocab, no merges are touched.
    Returns True when a rename happened.
    """
    config_path = out_dir / "tokenizer_config.json"
    if not config_path.exists():
        return False
    with config_path.open("r", encoding="utf-8") as f:
        config = json.load(f)
    extra = config.get("extra_special_tokens")
    if not isinstance(extra, list):
        return False
    if "additional_special_tokens" in config:
        # Both present: the list-typed one already exists, so just drop the
        # 5.x-only key rather than clobbering it.
        config.pop("extra_special_tokens")
    else:
        config["additional_special_tokens"] = config.pop("extra_special_tokens")
    with config_path.open("w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    return True


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.merge_adapter",
        description="Merge a LoRA adapter into an fp16 base model for GGUF conversion.",
    )
    parser.add_argument("--adapter", type=Path, required=True, help="trained adapter directory")
    parser.add_argument(
        "--out-dir", type=Path, required=True, help="where to write the merged model"
    )
    parser.add_argument(
        "--base-model",
        default=None,
        help="override the base model id (default: read from the adapter config)",
    )
    parser.add_argument(
        "--dtype",
        default="float16",
        choices=("float16", "bfloat16", "float32"),
        help="merge precision (default float16, matching QuantConfig.merge_dtype)",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="device to merge on (default cpu -- deliberately not the GPU)",
    )
    return parser


def resolve_base_model(adapter_dir: Path, override: str | None) -> str:
    if override:
        return override
    config_path = adapter_dir / "adapter_config.json"
    if not config_path.exists():
        raise FileNotFoundError(
            f"{config_path} not found; pass --base-model explicitly if this "
            "adapter was saved without its config."
        )
    with config_path.open("r", encoding="utf-8") as f:
        config = json.load(f)
    base = config.get("base_model_name_or_path")
    if not base:
        raise ValueError(
            f"{config_path} has no base_model_name_or_path; pass --base-model explicitly."
        )
    return base


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not args.adapter.exists():
        raise FileNotFoundError(f"adapter directory not found: {args.adapter}")

    base_model = resolve_base_model(args.adapter, args.base_model)
    dtype = getattr(torch, args.dtype)
    print(f"base model : {base_model}")
    print(f"adapter    : {args.adapter}")
    print(f"merging on : {args.device} at {args.dtype}")

    base = AutoModelForCausalLM.from_pretrained(
        base_model, torch_dtype=dtype, device_map=args.device
    )
    merged = PeftModel.from_pretrained(base, str(args.adapter)).merge_and_unload()
    merged.save_pretrained(args.out_dir, safe_serialization=True)

    # The tokenizer must travel with the model: convert_hf_to_gguf.py reads it
    # from the same directory, and the chat template is what makes the
    # benchmark prompt identical across variants.
    tokenizer_source = args.adapter if (args.adapter / "tokenizer.json").exists() else base_model
    AutoTokenizer.from_pretrained(str(tokenizer_source)).save_pretrained(args.out_dir)

    if normalize_tokenizer_config(args.out_dir):
        print(
            "tokenizer_config.json: renamed extra_special_tokens -> "
            "additional_special_tokens for transformers 4.x compatibility "
            "(convert_hf_to_gguf.py pins 4.57.6). Metadata only."
        )

    total = sum(p.numel() for p in merged.parameters())
    print(f"\nmerged model written to {args.out_dir} ({total / 1e9:.2f}B params)")
    print(VERIFY_NOTE)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
