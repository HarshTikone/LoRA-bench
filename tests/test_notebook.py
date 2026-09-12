"""Static contracts for the GPU-only Colab notebook."""

import ast
import json
from pathlib import Path

NOTEBOOK_PATH = Path("notebooks/finetune.ipynb")


def load_notebook() -> dict:
    return json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))


def python_only(source: str) -> str:
    """Replace IPython shell/magic lines with same-indent Python no-ops."""
    lines = []
    for line in source.splitlines(keepends=True):
        stripped = line.lstrip()
        if stripped.startswith(("!", "%")):
            indent = line[: len(line) - len(stripped)]
            lines.append(f"{indent}pass\n")
        else:
            lines.append(line)
    return "".join(lines)


def test_every_notebook_code_cell_parses_as_python_after_magics_are_removed():
    notebook = load_notebook()
    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert code_cells
    for cell in code_cells:
        ast.parse(python_only("".join(cell["source"])))


def test_notebook_is_committed_without_execution_outputs():
    notebook = load_notebook()
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            assert cell["execution_count"] is None
            assert cell["outputs"] == []


def test_run_mode_is_validated_with_smoke_as_the_bounded_default():
    notebook = load_notebook()
    source = "\n".join(
        "".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"
    )
    assert 'RUN_MODE = "smoke"' in source
    assert 'RUN_MODE not in {"smoke", "full"}' in source
    assert 'SMOKE_TEST = RUN_MODE == "smoke"' in source
    assert "SMOKE_TEST = True" not in source
    assert "64 if SMOKE_TEST else None" in source
    assert "16 if SMOKE_TEST else None" in source
    assert "PROBE_MAX_STEPS = 2 if SMOKE_TEST else 50" in source
    # Not a literal 4: this notebook has to run on a 16 GiB T4 and an 8 GiB
    # local card. What must hold is the invariant that motivated the number --
    # eval never runs at a bigger batch than training, and never above 4.
    # (HF defaults it to 8, which OOMs an 8 GiB card on the logits alone.)
    assert "PROBE_EVAL_BATCH_SIZE = min(4, PROBE_BATCH_SIZE)" in source
    assert "FULL_EVAL_BATCH_SIZE = min(4, FULL_BATCH_SIZE)" in source
    assert "ALL_SWEEP_CANDIDATES[:1] if SMOKE_TEST else ALL_SWEEP_CANDIDATES" in source
    assert "expected_candidates = 1 if SMOKE_TEST else 3" in source
    assert "[8] if SMOKE_TEST else [8, 16, 32]" in source


def test_full_mode_records_reproducible_sweep_and_training_evidence():
    notebook = load_notebook()
    source = "\n".join(
        "".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"
    )
    assert "SEED = 42" in source
    assert source.count('"r": 8, "lora_alpha": 16') == 1
    assert source.count('"r": 16, "lora_alpha": 32') == 1
    assert source.count('"r": 32, "lora_alpha": 64') == 1
    assert '"selection_rule": "lowest finite completion-only validation loss"' in source
    assert 'os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")' in source
    assert source.index("PYTORCH_CUDA_ALLOC_CONF") < source.index("import torch")
    assert source.count("prediction_loss_only=True") == 2
    assert "per_device_eval_batch_size=PROBE_EVAL_BATCH_SIZE" in source
    assert "per_device_eval_batch_size=FULL_EVAL_BATCH_SIZE" in source
    assert "FULL_EPOCHS = 3" in source
    assert '"completed_optimizer_steps": trainer.state.global_step' in source
    assert '"log_history": trainer.state.log_history' in source
    assert '"peak_vram_bytes": torch.cuda.max_memory_allocated()' in source
    # Path, not prefix: WORK_DIR is /content on Colab and a local folder off it.
    assert 'with open(WORK_DIR / "full_training_result.json", "w")' in source
    assert source.count('"run_mode": RUN_MODE') >= 6


def test_saved_adapter_is_reloaded_into_a_fresh_four_bit_base_for_generation():
    notebook = load_notebook()
    source = "\n".join(
        "".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"
    )
    save_index = source.index("model.save_pretrained(ADAPTER_DIR)")
    delete_index = source.index("del model, trainer", save_index)
    reload_index = source.index(
        "PeftModel.from_pretrained(load_base_model(for_training=False), ADAPTER_DIR)",
        delete_index,
    )
    generation_index = source.index("reload_output = generate(model", reload_index)
    assert save_index < delete_index < reload_index < generation_index
    assert 'getattr(model, "is_loaded_in_4bit", False)' in source
    assert '"fresh_base_model": True' in source
    assert '"base_loaded_in_4bit"' in source
    assert '"do_sample": False' in source
    assert 'return_tensors="pt", add_special_tokens=False' in source


def test_notebook_installs_and_runs_repo_code_with_the_active_kernel():
    notebook = load_notebook()
    source = "\n".join(
        "".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"
    )
    assert "%pip install -q -e ." in source
    assert "%pip install -q -U transformers" in source
    assert "!pip install" not in source
    assert "importlib.invalidate_caches()" in source
    assert 'source_path = (Path(REPO_DIR) / "src").resolve()' in source
    assert "sys.path.insert(0, str(source_path))" in source
    assert "package_path = Path(lora_bench.__file__).resolve()" in source
    assert "package_path.is_relative_to(Path(REPO_DIR).resolve())" in source
    assert "!{sys.executable} -m lora_bench.data.cvefixes" in source


def _cell_sources(notebook):
    return ["".join(cell["source"]) for cell in notebook["cells"]]


def test_training_artifact_download_happens_before_the_benchmark_section():
    """Day 2's contract, scoped to Day 2: the training-artifact zip still
    gets packaged, and still before Day 3's benchmark section begins -- it
    is no longer the notebook's final action now that Day 3 extended the
    pipeline past it (data prep -> fine-tune -> quantize -> benchmark ->
    report is the whole point; the notebook's terminal action should be
    the last stage that actually exists, not frozen at Day 2's)."""
    notebook = load_notebook()
    sources = _cell_sources(notebook)
    packaging_index = next(
        i
        for i, source in enumerate(sources)
        if 'artifact_name = "lora_bench_smoke_artifacts"' in source
    )
    packaging_source = sources[packaging_index]
    assert "lora_bench_smoke_artifacts" in packaging_source
    assert "full_training_result.json" in packaging_source
    assert "run_metadata.json" in packaging_source
    assert "reloaded_generation.json" in packaging_source
    assert "lora_sweep_results.json" in packaging_source
    assert "preprocessing_counters.json" in packaging_source
    assert "write_checksums(artifact_dir, RUN_MODE)" in packaging_source
    assert "sha256_file(artifact_dir / relative_path) == digest" in packaging_source
    # The download is Colab-only -- off Colab the archive stays on disk and
    # the cell says so instead of crashing on an import of google.colab.
    # What must hold is that nothing in this cell happens after the archive
    # is built except handing it over.
    assert "files.download(archive_path)" in packaging_source
    assert packaging_source.index("make_archive") < packaging_source.index("files.download(")
    assert "if IS_COLAB:" in packaging_source

    benchmark_index = next(
        i for i, source in enumerate(sources) if "Benchmark: base vs. fine-tuned" in source
    )
    assert packaging_index < benchmark_index, (
        "training-artifact packaging must still precede the benchmark section"
    )
    later_source = "\n".join(sources[packaging_index + 1 :])
    assert "files.download(" not in later_source


def test_benchmark_table_render_is_the_final_notebook_action():
    notebook = load_notebook()
    final_cell = notebook["cells"][-1]
    assert final_cell["cell_type"] == "code"
    final_source = "".join(final_cell["source"])
    assert "render_markdown_table" in final_source
    assert "summarize_all" in final_source
    assert "read_benchmark_jsonl" in final_source
