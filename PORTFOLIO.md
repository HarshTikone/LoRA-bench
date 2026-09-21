# Portfolio case study: LoRA Bench

[Explore the interactive demo](https://lora-bench-interview-demo.harshtikonehs28.chatgpt.site) to walk through the problem, engineering approach, and real held-out examples in an interview. The public demo presents summarized evidence and does not generate patches.

## The short version

I built a reproducible research pipeline to test whether a small open-source
code model could learn from real vulnerability-fix examples without
full-model retraining. On a 50-example held-out benchmark, QLoRA
fine-tuning improved reference-code similarity on **44 examples** and
raised mean similarity from **0.151 to 0.333 (2.2×)**. I also produced a
Q4_K_M deployment artifact **68% smaller** than the merged fp16 weight
file, and built the evaluation and provenance checks needed to explain
what those numbers do—and do not—mean.

This is a measured ML engineering prototype, not an automated security
repair product.

## Why it matters

Teams considering a domain-specific code assistant need evidence before
investing in model training or deployment. A demo can make a model look
persuasive without showing whether it improves on unseen examples, what
it costs to run, or where it fails. LoRA Bench turns those questions into
a repeatable experiment: the same held-out examples, identical prompts,
paired output comparisons, explicit model and dataset provenance, and
failure cases alongside the wins.

## What I built

1. **Data preparation:** cleaned and deduplicated CVEfixes records,
   split by CVE group to reduce leakage, validated configuration, and
   saved manifests for reproducibility.
2. **Efficient training:** fine-tuned Qwen2.5-Coder-1.5B-Instruct with
   4-bit QLoRA, completion-only labels, a three-candidate rank sweep,
   and a three-epoch training run. A free-tier Colab T4 smoke test
   validated that the training path fit the target GPU.
3. **Deployment path:** saved the adapter, merged it into fp16 weights,
   converted it to GGUF, and quantized it to Q4_K_M. A merge-fidelity
   check caught a measurable validation-loss change before that artifact
   was treated as equivalent to the adapter.
4. **Evaluation:** benchmarked base, adapter, and quantized variants on
   the same 50 test examples; calculated similarity, exact match,
   latency, memory where measurable, paired changes, confidence
   intervals, and failure cases. The report is generated from saved
   records rather than hand-entered numbers.

## Outcome and honest interpretation

The strongest result is the **paired fine-tuning gain**: 44/50 examples
improved, six regressed, and mean similarity rose by +0.182 (95%
bootstrap interval +0.128 to +0.241). This demonstrates that
parameter-efficient training shifted model outputs toward the reference
fixes on this sample.

The result is intentionally narrower than “the model fixes CVEs.” Exact
match was 0/50, some references are noisy compilations of code and
release notes, and one inspected failure repeated irrelevant code. No
compiler, test suite, or security expert verified generated patches.
The quantized artifact also carries known merge drift; its apparent
speed advantage is not a controlled GPU-versus-GPU comparison because
`llama.cpp` ran on CPU while PyTorch used the laptop GPU. These limits
are part of the engineering judgment: they prevent a promising research
signal from being marketed as a production guarantee.

Full methods, metrics, and evidence hashes are in [RESULTS.md](RESULTS.md).

## Resume-ready project entry

**LoRA Bench — Efficient Fine-Tuning and Evaluation of a Security-Code LLM**

- Built a reproducible CVEfixes-to-QLoRA pipeline for a 1.5B-parameter
  code model, including group-aware data splits, validation, rank sweep,
  artifact provenance, and merge-fidelity checks.
- Improved held-out reference-code similarity on **44/50 paired
  examples**; mean similarity rose **2.2× (0.151 → 0.333)** versus the
  base model, with a positive paired 95% bootstrap interval.
- Produced a **68% smaller Q4_K_M weight artifact** and a three-variant
  benchmark/reporting harness with latency, quality, confidence
  intervals, and documented failure analysis.

**Stack:** Python, PyTorch, Transformers, PEFT, bitsandbytes, Hugging Face
Datasets, llama.cpp/GGUF, pytest, Google Colab, WSL2.

## A 30-second interview explanation

“I wanted to see whether a small code model could become more useful on
vulnerability-fix tasks without the cost of full fine-tuning. I built the
data pipeline, ran a QLoRA rank sweep, trained the adapter, then compared
base, fine-tuned, and quantized outputs on the same held-out examples.
The fine-tuned model moved closer to the reference fix in 44 of 50 cases
and more than doubled mean similarity. I also found where the benchmark
could mislead—no exact patch matches, noisy references, and merge drift—
so I report this as a promising, reproducible prototype rather than a
security autopatcher.”
