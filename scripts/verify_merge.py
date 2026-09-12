"""Check whether merging changed the model (Day 3 Step 5 / ADR-0006 gate).

The adapter was trained against NF4-*dequantized* weights (base in 4-bit +
PeftModel). Merging into a true fp16 base is different arithmetic, and every
quality number downstream of the merge inherits whatever that arithmetic did.
This script answers the only question that matters: do the two forms of the
model agree, measured together, right now?

**Never compares against a historical loss.** ADR-0006's 0.8702 was measured
under transformers 5.16.1; the merge/GGUF pipeline downgrades this venv to
4.57.6. Comparing across that gap repeats the mistake ADR-0006 already
documents for eval batch size -- two numbers produced by different
loss-computation code are not comparable just because both are called
"eval loss". Instead this script loads *both* models in one process, under
whatever transformers version is actually installed, and diffs them against
each other.

**Device and compute dtype auto-detect, and both models get the same
choice.** With CUDA available, both run at bf16 (matching the training
notebook's own `torch.bfloat16 if torch.cuda.is_bf16_supported() else
torch.float16` choice) on the GPU. Without CUDA, both fall back to fp32 on
CPU: fp16 matmul on a CPU with no fast vectorized half-precision path is
10x+ slower than fp32 (measured directly: a 320-token forward pass took ~6s
at fp32 vs. did not finish in 120s at fp16). Either way this does not weaken
the check: the merged model's *weights* stay exactly what Step 4 wrote, and
the base+adapter path still dequantizes NF4 the same way training did.
Compute dtype/device changes numeric noise, identically, on both sides --
it does not change which weights are being compared.

torch/peft/transformers/datasets are imported inside main() so this module
stays importable (and its CLI testable) in a plain CPU environment without
them, matching merge_adapter.py.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

FIDELITY_NOTE = """
Merge-fidelity result.

  within a few thousandths -> merge is faithful; record both numbers (and the
                               transformers version) in ADR-0006
  materially worse         -> real drift; report it as a property of the
                               quantized row, not a bug to hide

Either outcome is publishable. Not measuring it is not.
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.verify_merge",
        description=(
            "Compare base+adapter (NF4) eval loss against the merged fp16 "
            "model's eval loss, both measured in this process."
        ),
    )
    parser.add_argument("--adapter", type=Path, required=True, help="trained adapter directory")
    parser.add_argument("--merged", type=Path, required=True, help="merged fp16 model directory")
    parser.add_argument(
        "--base-model",
        default=None,
        help="override the base model id (default: read from the adapter config)",
    )
    parser.add_argument(
        "--config", type=Path, default=Path("configs/default.yaml"), help="training config"
    )
    parser.add_argument(
        "--val-path", type=Path, default=Path("data/processed/val.jsonl"), help="val split"
    )
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=1,
        help="per_device_eval_batch_size for both models (default 1, matching the "
        "training run's low-VRAM eval setting)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="evaluate only the first N retained val examples (default: all). "
        "Applied identically to both models.",
    )
    parser.add_argument(
        "--out-json", type=Path, default=None, help="write the comparison JSON here"
    )
    parser.add_argument(
        "--device",
        default=None,
        help="device for both models (default: cuda if available, else cpu)",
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
    from datasets import Dataset
    from peft import PeftModel
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
    )

    from lora_bench.config import load_config
    from lora_bench.data.cvefixes import read_jsonl
    from lora_bench.training import (
        IGNORE_INDEX,
        CompletionOnlyDataCollator,
        TokenizationDropReason,
        tokenize_training_example,
    )

    if not args.adapter.exists():
        raise FileNotFoundError(f"adapter directory not found: {args.adapter}")
    if not args.merged.exists():
        raise FileNotFoundError(f"merged model directory not found: {args.merged}")

    base_model = resolve_base_model(args.adapter, args.base_model)
    cfg = load_config(str(args.config))
    max_seq_len = cfg.model.max_seq_len

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda":
        # Matches the training notebook's own dtype choice.
        compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        # fp16 matmul on CPU has no fast vectorized path; fp32 is what makes
        # this tractable at all without CUDA.
        compute_dtype = torch.float32
    print(f"device: {device}  compute dtype: {compute_dtype}")

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    val_examples = read_jsonl(str(args.val_path))
    records = []
    drops: Counter[str] = Counter({reason.value: 0 for reason in TokenizationDropReason})
    for example in val_examples:
        outcome = tokenize_training_example(example, tokenizer, max_seq_len)
        if not outcome.kept:
            drops[outcome.drop_reason.value] += 1
            continue
        assert any(label != IGNORE_INDEX for label in outcome.record["labels"])
        records.append(outcome.record)
        if args.limit is not None and len(records) >= args.limit:
            break
    if not records:
        raise ValueError("No val examples survived tokenization -- nothing to evaluate.")
    val_ds = Dataset.from_list(records)
    print(
        f"val split: {len(val_examples)} source, {len(val_ds)} retained "
        f"(limit={args.limit}), drops={dict(drops)}"
    )

    collator = CompletionOnlyDataCollator(tokenizer=tokenizer, pad_to_multiple_of=8)
    eval_args = TrainingArguments(
        output_dir=str(Path(args.merged).parent / "verify_merge_scratch"),
        per_device_eval_batch_size=args.eval_batch_size,
        report_to="none",
        prediction_loss_only=True,
    )

    def evaluate(model, label: str) -> dict:
        model.eval()
        trainer = Trainer(model=model, args=eval_args, eval_dataset=val_ds, data_collator=collator)
        started = time.time()
        metrics = trainer.evaluate()
        elapsed = time.time() - started
        print(f"{label}: eval_loss={metrics['eval_loss']:.6f}  ({elapsed:.1f}s)")
        del trainer
        return {"eval_loss": metrics["eval_loss"], "elapsed_seconds": elapsed}

    print(f"\nloading base+adapter (NF4): {base_model} + {args.adapter}")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    base = AutoModelForCausalLM.from_pretrained(
        base_model, quantization_config=bnb_config, device_map=device
    )
    assert getattr(base, "is_loaded_in_4bit", False), "base model did not load in 4-bit"
    adapter_model = PeftModel.from_pretrained(base, str(args.adapter))
    base_result = evaluate(adapter_model, "base(NF4)+adapter")
    del base, adapter_model
    import gc

    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    print(f"\nloading merged model ({compute_dtype} compute): {args.merged}")
    merged_model = AutoModelForCausalLM.from_pretrained(
        str(args.merged), torch_dtype=compute_dtype
    ).to(device)
    merged_result = evaluate(merged_model, f"merged_fp16 ({compute_dtype} compute)")
    del merged_model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    import transformers

    delta = merged_result["eval_loss"] - base_result["eval_loss"]
    result = {
        "base_adapter_eval_loss": base_result["eval_loss"],
        "merged_eval_loss": merged_result["eval_loss"],
        "delta": delta,
        "transformers_version": transformers.__version__,
        "eval_batch_size": args.eval_batch_size,
        "val_examples_evaluated": len(val_ds),
        "device": device,
        "compute_dtype": str(compute_dtype),
        "base_adapter_elapsed_seconds": base_result["elapsed_seconds"],
        "merged_elapsed_seconds": merged_result["elapsed_seconds"],
    }
    print(f"\n{json.dumps(result, indent=2)}")
    print(FIDELITY_NOTE)

    if args.out_json:
        with args.out_json.open("w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(f"wrote {args.out_json}")

    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
