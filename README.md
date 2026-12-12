# LoRA Bench

An end-to-end **research prototype for measuring whether parameter-efficient
fine-tuning helps a code model reproduce vulnerability fixes**. It prepares
CVEfixes data, runs a three-rank QLoRA sweep, trains a 1.5B-parameter model,
merges and quantizes the adapter, and compares base, fine-tuned, and GGUF
variants on a held-out test set. It is a benchmark, **not an autonomous
security-patching tool**.

**[Try the interactive interview demo](https://lora-bench-interview-demo.harshtikonehs28.chatgpt.site)** — a guided explanation of the motivation, build, measured outcomes, and selected held-out cases. It uses summarized saved results, not live security-patch generation.

On the latest saved 50-example local benchmark, fine-tuning improved
reference-code similarity on **44/50 examples**. Mean similarity increased
from **0.151 to 0.333** (a **2.2×** increase); the paired mean improvement
was **+0.182** with a 95% bootstrap interval of **+0.128 to +0.241**.
The quantized GGUF is **68% smaller** than the merged fp16 weight file.
These are measured research results, not claims of functional or security
correctness. See [Results](RESULTS.md) for the full table, methods, failure
analysis, and caveats, and [Portfolio case study](PORTFOLIO.md) for a
non-technical overview.

The full training and 50-example benchmark ran on a local RTX 5050 laptop
GPU; the GGUF variant was served by `llama.cpp` on CPU under WSL2. A free
Colab T4 smoke run validated the training stack, but an unattended
train-to-GGUF-to-benchmark Colab run is **not yet complete**. Earlier
12-example CPU-only measurements remain documented in [ADR-0007](ADR.md)
as historical results, not mixed into the latest comparison.

## What's here vs. what's coming

| Piece | Runs where | Status |
|---|---|---|
| Data prep (CVEfixes -> instruction JSONL) | here (CPU, tested) | done (Day 1) |
| LoRA/QLoRA fine-tune + rank sweep | local (full run) | done (Day 2) — r=32, best val loss 0.8702 |
| GGUF conversion + Q4_K_M quantization | local CPU + WSL2 (llama.cpp) | done (Day 3) — see ADR-0006 for sizes/provenance |
| Merge-fidelity check (`scripts/verify_merge.py`) | here (CPU, tested) | done (Day 3) — real drift found, see ADR-0006 |
| GPU-backed base and adapter benchmark | local GPU | done — 50 paired test examples |
| Eval/benchmark harness code (quality/latency/memory/cost) | here (CPU, tested) | done (Day 3) |
| Historical 12-example benchmark | local CPU (notebook) | done (Day 3) — see ADR-0007 |
| Saved-artifact 50-example benchmark + report | local GPU + WSL2 CPU | done — see RESULTS.md |
| Unattended end-to-end Colab run | Colab | pending (Day 4): GGUF conversion, quantization, and server startup are still external steps |

The latest local report was generated from 150 saved prediction records
(50 matched examples × 3 variants), not transcribed from console output.
The raw dataset-derived records stay out of Git; [RESULTS.md](RESULTS.md)
records their checksums and aggregate findings. No Colab end-to-end
comparison numbers are claimed.

## Repo layout

```
src/lora_bench/
  config.py          # typed, validated YAML config (data/model/lora/eval/quant sections)
  eval.py            # benchmark harness: scoring, bootstrap CIs, comparison, markdown table (CPU, tested)
  report.py          # complete-run checks and evidence-backed Markdown report
  data/
    schema.py         # FixDiffExample record shape
    cvefixes.py        # CVEfixes -> instruction-tuning JSONL pipeline
    sample_records.json  # bundled --dry-run/test sample (real package data, not a tests/ path)
scripts/
  merge_adapter.py    # merge a trained LoRA adapter into an fp16 base model (CPU), for GGUF conversion
  verify_merge.py     # merge-fidelity check: base+adapter vs. merged model, one process, one transformers version
  run_saved_benchmark.py  # benchmark saved adapter + served GGUF without retraining
  scan_dataset.py      # dataset diagnostics
  token_budget.py      # checks example token lengths against model.max_seq_len
configs/default.yaml  # the config values actually used by a run
tests/                 # unit tests (no network by default — see "Tests" below)
notebooks/
  finetune.ipynb      # Day 2/3: data prep + LoRA/QLoRA fine-tune + rank sweep, + benchmark producer cells
  README.md            # what's in the notebook, and what runs outside it instead
ADR.md                 # dated decisions that specialize the default stack, and why
ROADMAP.md             # day-by-day scope, so later days don't creep into each other
```

## Setup (local, repo-side only)

This installs only the CPU-side tooling (data prep, config, tests) — not
the GPU stack, which lives in the Colab notebook instead
(`requirements-colab.txt` documents it but is not meant to be pip-installed
here).

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements-repo.txt
.venv/Scripts/pip install -e .
```

(On macOS/Linux use `.venv/bin/pip` instead of `.venv/Scripts/pip`.)

Copy `.env.example` to `.env` and fill in `HF_TOKEN` (a free, read-scope
Hugging Face token) if you want to run data prep against the live dataset.
The CLI loads `.env` automatically (via `python-dotenv`, searching from
wherever you run the command upward — same convention as `.git`) before
touching the network, so nothing else needs to reference the token
explicitly: `huggingface_hub` picks `HF_TOKEN` up from the environment on
its own. `.env` is git-ignored and is for this repo-side tooling only —
inside the Colab notebook, set the same token via Colab's Secrets panel
instead; never hardcode a token in a notebook cell or commit it.

## Running data prep

Against the live Hugging Face dataset (needs network; `HF_TOKEN` in `.env`
raises the anonymous rate limit but isn't strictly required for this
public dataset):

```bash
.venv/Scripts/python -m lora_bench.data.cvefixes --config configs/default.yaml --out-dir data/processed
```

Writes `data/processed/{train,val,test}.jsonl` plus `manifest.json`
alongside them — the config used (including the pinned dataset revision),
this package's version, the git commit that produced the run (if
available), per-split counts, and a breakdown of *why* every dropped row
was dropped. `data/` is git-ignored — it's regenerated from the script,
not checked in; the manifest is what lets a later run (or a human) tell
what a given `train.jsonl` actually came from. The command also prints
that drop-reason breakdown and exits non-zero (`--min-examples`, default
1) if too few examples survive filtering, instead of silently succeeding
on an empty dataset.

Without network, to sanity-check the pipeline wiring against the bundled
fixture sample instead of the real dataset:

```bash
.venv/Scripts/python -m lora_bench.data.cvefixes --dry-run --out-dir /tmp/lora_bench_dryrun
```

## Running the fine-tuning notebook (Day 2, Colab, GPU)

`notebooks/finetune.ipynb` runs data prep + LoRA/QLoRA fine-tuning + the
rank sweep, entirely inside Colab on the free T4 tier:

1. Push this repo to GitHub if you haven't (the notebook's first code
   cell clones it — see the notebook's own "Before you start" for the
   private-repo case).
2. Open the notebook in Colab (upload it, or open directly from GitHub).
3. **Runtime > Change runtime type > T4 GPU.**
4. Optional: add an `HF_TOKEN` secret (Colab's key-icon sidebar panel) —
   raises Hub rate limits, not required since the dataset/model are public.
5. The committed default is `RUN_MODE = "smoke"`. It trains only one
   rank-8 adapter for two optimizer steps and cannot silently run the full
   sweep. This path passed on a real T4 at commit `8722bc5`.
6. For the approved full Day 2 run, use a fresh T4 runtime and change only
   `RUN_MODE` to `"full"`. This runs ranks 8/16/32 for 50 steps each with
   seed 42, selects the lowest finite completion-only validation loss, and
   trains that configuration for three epochs.
7. Download and privately preserve `lora_bench_training_artifacts.zip`.
   Return the ZIP for checksum/result review; do not commit adapter weights.

The first returned smoke ZIP verified this path on a Tesla T4 at commit
`8722bc5`: two rank-8 steps completed, completion-only validation loss was
finite (`1.2186365`), peak allocated VRAM was `9,274,672,640` bytes, and a
freshly reloaded adapter generated a non-empty deterministic response. The
private ZIP's SHA-256 is recorded in `docs/REVIEW.md`; these smoke figures are
stack-validation evidence, not a rank decision or a quality benchmark.
They were measured at Hugging Face's default eval batch of 8. Later
local/low-VRAM runs eval at batch 1; Trainer's unweighted per-batch
average puts those losses on a different scale, so they must not appear
in the same table as this Colab number.
Full-mode artifacts add all three probe results, the selected winner,
three-epoch trainer history, fresh-base reload evidence, and SHA-256 hashes
for every staged payload file (excluding the checksum manifest itself).

## Quantizing to GGUF (local, and a Windows 11 Home wall you will hit)

`scripts/merge_adapter.py` merges the trained adapter into an fp16 base
model on CPU; llama.cpp's `convert_hf_to_gguf.py` then converts that to GGUF,
and `llama-quantize` produces the Q4_K_M artifact. See ADR-0006 for exact
commands and versions.

**If you are on Windows 11 Home with Smart App Control enabled, llama.cpp's
prebuilt binaries will not run natively** — SAC's code-integrity policy
blocks their unsigned executables (`llama-quantize.exe` fails to load
`llama.dll`, identically for the CUDA and CPU builds; Windows Event Viewer's
CodeIntegrity log shows Event 3077 for each). SAC can only be turned off
permanently — re-enabling it requires reinstalling Windows — so this project
did not disable it. Run llama.cpp's tooling from **WSL2** instead:

```bash
wsl --install                 # if you don't have a WSL2 distro yet
wsl sudo apt-get install -y libgomp1   # llama.cpp links OpenMP; Ubuntu's WSL image ships without it
```

Then fetch a prebuilt release from llama.cpp's GitHub releases and run
`llama-quantize`/`llama-cli` from WSL2. ADR-0006 records this project's
actual converter and quantizer versions, including the GPU-driver recovery
that followed the earlier CPU-only run.

Before running the converted model on *anything* downstream (benchmarking,
serving), run the merge-fidelity check:

```bash
.venv/Scripts/python scripts/verify_merge.py \
  --adapter <adapter dir> --merged <merged fp16 dir> --limit 50
```

It loads base(4-bit)+adapter and the merged model in one process and diffs
their eval loss against each other — never against a number recorded under a
different `transformers` version (see ADR-0006's tokenizer/version notes for
why that comparison would be meaningless).

## Running a new saved-artifact benchmark

For a **new benchmark of the existing saved adapter and GGUF** (without
retraining), keep `llama-server` running against
`lora_bench-Q4_K_M.gguf` and use `scripts/run_saved_benchmark.py` from the
repository root in a CUDA-enabled Python environment with the repo package,
`torch`, `transformers`, `peft`, `bitsandbytes`, and `requests` installed:

```powershell
python scripts/run_saved_benchmark.py --adapter "C:\path\to\adapter" --out-dir data\benchmark\new-run
```

It checks the served model identity, uses the held-out test split and the
configured 50-example/300-token limits, and writes records, manifest, and
`report.md` only after all three variants finish. It uses the GPU for the
base and adapter, CPU `llama-server` for Q4_K_M. The cost rates are
historical estimates, not current prices. Use a new empty output
directory for each run. The existing 50-example result and its caveats are
summarized in [RESULTS.md](RESULTS.md).

The notebook's benchmark section (data prep -> fine-tune -> quantize ->
**benchmark** -> report) needs `llama-server` already running against the
Q4_K_M GGUF **from WSL's native filesystem** before its cells run:

```bash
wsl bash -c "cp /mnt/c/Users/<you>/lora_bench_runs/lora_bench-Q4_K_M.gguf ~/lora_bench_runs/"
wsl bash -c "cd ~/lcpp/llama-b<release> && ./llama-server -m ~/lora_bench_runs/lora_bench-Q4_K_M.gguf --port 8090 -c 2048"
```

WSL2 forwards `localhost`, so the notebook (running in Windows Python,
not WSL) reaches it at `http://127.0.0.1:8090` directly. ADR-0007
documents the earlier CPU-only run; [RESULTS.md](RESULTS.md) documents
the later mixed-hardware 50-example run.

## Tests

```bash
.venv/Scripts/python -m pytest
```

All tests run against fixtures or synthetic data — none hit the network,
so they run the same here, in CI, or on a laptop with no internet. A
`network` pytest marker is reserved for tests that deliberately hit a live
service (currently one: `test_prompt_is_a_training_prefix`, which needs the
real tokenizer's chat template); the default `-m "not network"` in
`pyproject.toml` skips those. Run them explicitly with
`.venv/Scripts/python -m pytest -m network`.

## Dataset

[`hitoshura25/cvefixes`](https://huggingface.co/datasets/hitoshura25/cvefixes)
on Hugging Face — a flattened, per-row export of the CVEfixes research
dataset (Bhandari et al., *CVEfixes: Automated Collection of
Vulnerabilities and Their Fixes from Open-Source Software*, PROMISE 2021):
CVE/CWE metadata plus `vulnerable_code`/`fixed_code`/diff per fix commit,
mined from real open-source GitHub repositories. See
[ADR-0002](ADR.md#adr-0002--dataset-hitoshura25cvefixes-hugging-face-mirror-of-cvefixes)
for why this source over the raw Zenodo dump.

**Attribution/license note:** the dataset wrapper is Apache-2.0, but the
individual code snippets it contains originate from many different
upstream GitHub projects, each under its own license. This project uses
them for research/fine-tuning in the same spirit as the original CVEfixes
paper; it does not relicense or redistribute those projects' source code
beyond the short fix-diff excerpts the dataset already provides.

## Base model

`Qwen/Qwen2.5-Coder-1.5B-Instruct` (Apache-2.0). See
[ADR-0001](ADR.md#adr-0001--base-model-qwen25-coder-15b-instruct) for why.

## License

This repo's own code is [MIT-licensed](LICENSE). That covers the code in
this repository only — it doesn't relicense the CVEfixes-derived dataset
or the base model, each under its own terms noted above.

## Hard constraints this project holds itself to

- Free tier only — no paid API keys, no paid Colab tier assumed.
- Secrets never committed: `HF_TOKEN` lives in a git-ignored `.env` here
  and in Colab's Secrets panel there, never in a notebook cell or history.
- Every day's diff gets a self-review pass (`.claude/agents/reviewer.md`)
  before being called done; open blocking items in `docs/REVIEW.md` block
  closing out the day.
- The eventual report has to show a quality metric that could regress (not
  just the wins), document the LoRA hyperparameter choice as a defended
  decision, and include real failure cases — a table with zero failures
  reads as cherry-picked.
