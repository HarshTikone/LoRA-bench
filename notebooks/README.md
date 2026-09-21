# Notebooks

`finetune.ipynb` covers data prep, LoRA/QLoRA fine-tuning, the rank sweep,
adapter save, and benchmark generation. Its bounded smoke mode passed on
a real Tesla T4 at commit `8722bc5`. A full three-rank sweep and
three-epoch training run later completed on a local GPU (ADR-0006), not
on Colab. The committed `RUN_MODE = "smoke"` default prevents an accidental
expensive run; change it to `"full"` only for an intentional fresh run.

Day 3 replaced the smoke-only flow above with a resumable full training run
(the notebook now completes the three-epoch fine-tune and saves
`lora_bench_adapter/`, r=32/alpha=64 per ADR-0006's sweep) and extracted
`to_prompt_messages(FixDiffExample)` alongside `to_chat_messages` so the
inference-time prompt has the same single, tested definition training does.
GGUF conversion, quantization, and the merge-fidelity check
(`scripts/merge_adapter.py`, `scripts/verify_merge.py`) run outside this
notebook — see the README's setup notes for why (Smart App Control blocks
llama.cpp's Windows binaries; that tooling runs in WSL2 instead) and ADR-0006
for the produced artifacts. The benchmark cells now write records and a
manifest; the final cell generates a report with paired changes and failure
IDs. This is not yet an unattended `data prep -> fine-tune -> quantize ->
benchmark -> report` pipeline: GGUF conversion/quantization and
`llama-server` startup still require separate steps. A separate
`scripts/run_saved_benchmark.py` path has now completed a 50-example local
run and produced the measured results in `RESULTS.md`. The notebook's
benchmark hardware assumptions are local-machine-specific; neither the
historical CPU benchmark nor the latest mixed-hardware run is a Colab
end-to-end result.
