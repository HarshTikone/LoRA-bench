# Notebooks

`finetune.ipynb` — Day 2: data prep (re-running Day 1's pipeline inside
Colab) through LoRA/QLoRA fine-tuning, including the rank sweep and
adapter save. Built to run standalone on a free-tier T4. Its bounded smoke
mode passed on a real Tesla T4 at commit `8722bc5`; the full three-rank
sweep and three-epoch training run are still pending. The committed
`RUN_MODE = "smoke"` default prevents an accidental expensive run; change
only that value to `"full"` in a fresh runtime for the reviewed Day 2 run
(see the notebook's own "Before you start"/"Next" sections).

Day 3 replaced the smoke-only flow above with a resumable full training run
(the notebook now completes the three-epoch fine-tune and saves
`lora_bench_adapter/`, r=32/alpha=64 per ADR-0006's sweep) and extracted
`to_prompt_messages(FixDiffExample)` alongside `to_chat_messages` so the
inference-time prompt has the same single, tested definition training does.
GGUF conversion, quantization, and the merge-fidelity check
(`scripts/merge_adapter.py`, `scripts/verify_merge.py`) run outside this
notebook — see the README's setup notes for why (Smart App Control blocks
llama.cpp's Windows binaries; that tooling runs in WSL2 instead) and ADR-0006
for the produced artifacts. The benchmark producer cells (quality/latency/
memory/cost across base/fine-tuned/quantized) are the remaining piece of the
`data prep -> fine-tune -> quantize -> benchmark -> report` pipeline this
notebook is meant to run end to end.
