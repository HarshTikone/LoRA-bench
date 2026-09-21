"""Benchmark saved base/adapter/GGUF artifacts without rerunning training.

Run from the repository root in a GPU Python environment with the repo and
requirements-colab.txt installed. llama-server must already serve the GGUF.
Outputs are written only after all three variants finish successfully.
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import time
from pathlib import Path

from lora_bench import __version__
from lora_bench.eval import (
    DEFAULT_GPU_HOURLY_USD,
    BenchmarkManifest,
    BenchmarkRecord,
    validate_comparable,
    write_benchmark_jsonl,
    write_benchmark_manifest,
)
from lora_bench.report import render_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--test", type=Path, default=Path("data/processed/test.jsonl"))
    parser.add_argument("--data-manifest", type=Path, default=Path("data/processed/manifest.json"))
    parser.add_argument("--server-url", default="http://127.0.0.1:8090")
    parser.add_argument("--gguf-name", default="lora_bench-Q4_K_M.gguf")
    parser.add_argument("--subset-size", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--gpu-hourly-usd", type=float, default=DEFAULT_GPU_HOURLY_USD)
    parser.add_argument("--cpu-hourly-usd", type=float, default=0.68)
    return parser


def check_server(session, url: str, gguf_name: str) -> None:
    response = session.get(f"{url}/v1/models", timeout=15)
    response.raise_for_status()
    models = response.json().get("data", [])
    names = [str(model.get("id", "")) for model in models]
    if not any(gguf_name in name for name in names):
        raise RuntimeError(
            f"llama-server did not identify the expected {gguf_name}; served models: {names}"
        )


def main() -> int:
    args = build_parser().parse_args()
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise ValueError(f"output directory is not empty: {args.out_dir}")
    if not (args.adapter / "adapter_config.json").is_file():
        raise FileNotFoundError(f"adapter_config.json missing from {args.adapter}")
    if not (args.adapter / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(f"adapter_model.safetensors missing from {args.adapter}")

    import bitsandbytes
    import peft
    import requests
    import torch
    import transformers
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    from lora_bench.config import load_config
    from lora_bench.data.cvefixes import read_jsonl, to_prompt_messages

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for the saved base/adapter benchmark")
    cfg = load_config(str(args.config))
    subset_size = args.subset_size or cfg.eval.subset_size
    max_new_tokens = args.max_new_tokens or cfg.eval.max_new_tokens
    if subset_size <= 0 or max_new_tokens <= 0:
        raise ValueError("subset-size and max-new-tokens must be positive")
    if cfg.eval.split != "test":
        raise ValueError("benchmark must use the held-out test split")
    with (args.adapter / "adapter_config.json").open(encoding="utf-8") as handle:
        adapter_config = json.load(handle)
    base_model = adapter_config["base_model_name_or_path"]
    if base_model != cfg.model.base_model:
        raise ValueError(f"adapter base model {base_model} != config {cfg.model.base_model}")
    examples = read_jsonl(args.test)[:subset_size]
    if len(examples) != subset_size:
        raise ValueError(f"test split has only {len(examples)} examples, expected {subset_size}")
    with args.data_manifest.open(encoding="utf-8") as handle:
        data_manifest = json.load(handle)

    session = requests.Session()
    server_url = args.server_url.rstrip("/")
    check_server(session, server_url, args.gguf_name)
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    records: list[BenchmarkRecord] = []

    def generate_torch(model, example):
        prompt = tokenizer.apply_chat_template(
            to_prompt_messages(example), tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
        prompt_tokens = inputs["input_ids"].shape[1]
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        output_ids = output[0][prompt_tokens:]
        return dict(
            prediction=tokenizer.decode(output_ids, skip_special_tokens=True),
            latency_seconds=elapsed,
            input_tokens=prompt_tokens,
            output_tokens=len(output_ids),
            peak_memory_bytes=torch.cuda.max_memory_allocated(),
            memory_metric="torch_max_memory_allocated",
        )

    def generate_gguf(example):
        started = time.perf_counter()
        response = session.post(
            f"{server_url}/v1/chat/completions",
            json={
                "messages": to_prompt_messages(example),
                "max_tokens": max_new_tokens,
                "temperature": 0,
            },
            timeout=600,
        )
        response.raise_for_status()
        elapsed = time.perf_counter() - started
        body = response.json()
        usage = body["usage"]
        return dict(
            prediction=body["choices"][0]["message"]["content"] or "",
            latency_seconds=elapsed,
            input_tokens=usage["prompt_tokens"],
            output_tokens=usage["completion_tokens"],
            peak_memory_bytes=None,
            memory_metric=None,
        )

    def run_variant(name, generate):
        for index, example in enumerate(examples, start=1):
            result = generate(example)
            records.append(
                BenchmarkRecord(
                    example_id=example.example_id,
                    cve_id=example.cve_id,
                    variant=name,
                    reference=example.output,
                    max_new_tokens=max_new_tokens,
                    greedy=True,
                    **result,
                )
            )
            print(f"{name}: {index}/{len(examples)}", flush=True)

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    base = AutoModelForCausalLM.from_pretrained(
        base_model, quantization_config=quant_config, device_map="cuda"
    )
    base.eval()
    run_variant("base", lambda example, model=base: generate_torch(model, example))
    del base
    gc.collect()
    torch.cuda.empty_cache()

    fine_base = AutoModelForCausalLM.from_pretrained(
        base_model, quantization_config=quant_config, device_map="cuda"
    )
    fine = PeftModel.from_pretrained(fine_base, str(args.adapter))
    fine.eval()
    run_variant("finetuned", lambda example, model=fine: generate_torch(model, example))
    del fine, fine_base
    gc.collect()
    torch.cuda.empty_cache()
    run_variant("quantized", generate_gguf)
    validate_comparable(records)

    git_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    driver_version = subprocess.run(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    manifest = BenchmarkManifest(
        git_sha=git_sha,
        lora_bench_version=__version__,
        base_model=base_model,
        base_model_revision=None,
        adapter_path=str(args.adapter.resolve()),
        quant_level=cfg.quant.level,
        gguf_converter_commit="434ddbbc0e30522e897670681e503b797c12b7c1",
        gguf_quantizer_version="b10883/91f6a6cf3",
        gpu_name=torch.cuda.get_device_name(0),
        gpu_driver_version=driver_version,
        transformers_version=transformers.__version__,
        peft_version=peft.__version__,
        bitsandbytes_version=bitsandbytes.__version__,
        torch_version=torch.__version__,
        split="test",
        subset_size=subset_size,
        max_new_tokens=max_new_tokens,
        greedy=True,
        data_prep_manifest=data_manifest,
    )
    rates = {
        "base": args.gpu_hourly_usd,
        "finetuned": args.gpu_hourly_usd,
        "quantized": args.cpu_hourly_usd,
    }
    report = render_report(records, manifest, hourly_usd=rates)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_benchmark_jsonl(args.out_dir / "benchmark_records.jsonl", records)
    write_benchmark_manifest(args.out_dir / "benchmark_manifest.json", manifest)
    (args.out_dir / "report.md").write_text(report, encoding="utf-8")
    print(f"Complete benchmark and report: {args.out_dir}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
