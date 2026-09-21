# Measured results — saved-artifact benchmark

This page summarizes the local run saved on 2026-09-21. It compares the
same 50 held-out CVEfixes examples across the unmodified base model, the
QLoRA adapter, and a merged Q4_K_M GGUF. Decoding was greedy with at most
300 new tokens per example. The benchmark used the local RTX 5050 GPU for
the two PyTorch variants and a CPU `llama.cpp` server under WSL2 for GGUF.
The hardware differs across rows, so latency and cost are observations,
**not a controlled acceleration claim**.

| Variant | Mean code similarity (95% bootstrap CI) | Exact match | Mean latency | Hit token cap | Peak measured GPU allocation |
|---|---:|---:|---:|---:|---:|
| Base | 0.151 (0.120–0.187) | 0/50 | 13.57 s | 70% | 1.14 GiB |
| Fine-tuned adapter | 0.333 (0.264–0.400) | 0/50 | 7.83 s | 10% | 1.17 GiB |
| Merged Q4_K_M GGUF | 0.347 (0.283–0.415) | 0/50 | 3.52 s | 4% | Not measured across WSL process boundary |

Fine-tuning raised mean sequence similarity **2.2×** relative to base.
On a paired, per-example comparison, **44 improved and 6 regressed**;
the mean similarity change was **+0.182** (95% paired bootstrap interval
**+0.128 to +0.241**). This is the clearest positive result of the
project: task-specific fine-tuning changed outputs in a measurable,
mostly favorable direction on held-out examples.

The GGUF's mean similarity was +0.014 above the adapter's, but that is
**not evidence quantization improved quality**: 24 examples improved, 25
regressed, and 1 was unchanged; the paired bootstrap interval for the
difference is **−0.027 to +0.052**. Moreover, the preceding fp16 merge
raised validation loss by **+0.1013** on the full 300-example validation
split, so GGUF quality combines merge and quantization effects. The
Q4_K_M file is 986,048,000 bytes versus 3,087,466,808 bytes for the
merged fp16 weight file, a **68% file-size reduction**. This compares the
model weight files, not a full application footprint.

## What the failures tell us

The benchmark reports zero exact matches. Exact match is especially strict
for long source-code patches, but zero means we cannot claim the model
reproduced any complete reference patch exactly. Similarity measures text
overlap after extracting code from model responses; it does **not** test
whether generated code compiles, fixes the vulnerability, or preserves
behavior. A higher similarity score supports a narrower conclusion than
“the model learned to patch vulnerabilities safely.”

We inspected saved predictions for low-scoring examples:

- `d912660f738123c3`: the fine-tuned model repeatedly emitted `return
  NULL;`, while the reference patch concerned image-header error handling.
  This is a genuine generation failure, not just a metric artifact.
- `813acae6dc3eaee2`: the reference combines release-note and code
  fragments for a web-security change. The model proposed related CSRF and
  clickjacking material, but not the complete target. This example shows
  both incomplete generation and a noisy, concatenated reference.
- `244c7f3ee1af84c1`: the quantized response used `yaml.safe_load`, a
  relevant security pattern, yet its low similarity reflects a reference
  that also contains tests and additional surrounding code. Lexical
  similarity cannot decide whether that shorter output is a valid patch.

These cases motivate a next evaluation phase with patch application,
compilation/tests, and expert security review. Until then, this project
is an honest fine-tuning and measurement prototype, not a deployable
auto-fix system.

## Reproducibility and scope

- Data: pinned `hitoshura25/cvefixes` revision
  `d4f5c4ea65329d9ccbb8a3b3149e5d06eda5edb2`; data prep retained
  2,400 train, 300 validation, and 300 test examples. The first 50 test
  examples were selected deterministically for this run.
- Training: Qwen2.5-Coder-1.5B-Instruct, NF4 QLoRA, ranks 8/16/32
  evaluated; rank 32, alpha 64 selected by validation loss, then trained
  for three epochs. Full-run details are in [ADR-0006](ADR.md).
- Run code: the saved manifest records HEAD
  `bc49417b294dc12563536f4aad5a54fa66ce74a7`, package 0.1.0,
  PyTorch 2.11.0+cu128, Transformers 4.57.6, PEFT 0.20.0,
  bitsandbytes 0.50.2, and NVIDIA driver 616.64. The new runner was
  uncommitted when the run occurred, so HEAD alone is **not** a complete
  code snapshot; its SHA-256 was
  `249511F372FF48F18C13703F2AE0FDEE441D651401904D15C28C363A09B1CB79`.
- Locally saved raw records SHA-256:
  `6AF4217A9064A941485F59E79B449EBCC4F1928BA6FCA409119325B0648ECC31`.
  Manifest SHA-256:
  `4D949F5B8A1414639EEA218DB739FD1C82682BEC3435392F3C87E7B3D36C6CDC`.
  Raw records stay Git-ignored because they contain dataset-derived code
  from upstream projects with varied licenses. The checksums identify the
  local evidence behind this public summary.
- Estimated cost per 1,000 output tokens in the generated local report
  uses historical hourly rates ($0.526 for a cloud T4 proxy and $0.68 for
  a CPU proxy). These are **not actual charges** for this laptop or
  current cloud quotes; they should not be used to rank mixed hardware.

The earlier 12-example, entirely CPU-based run remains in [ADR-0007](ADR.md)
as a separate historical result. Its latencies and cost are not combined
with this run's results.
