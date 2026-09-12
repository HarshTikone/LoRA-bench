"""Unit tests for the CVEfixes data-prep pipeline.

Most tests run against the bundled sample (src/lora_bench/data/sample_records.json,
loaded via _load_fixture_records) or synthetic in-memory records — no network
access, per pyproject.toml's `-m "not network"` default. One test is marked
`network`: it needs the real tokenizer's chat template to check that the
inference prompt is a genuine prefix of the training rendering.
"""

import json
import os
import random

import pytest

from lora_bench.config import Config, DataConfig
from lora_bench.data.cvefixes import (
    DropReason,
    _load_env_file,
    _load_fixture_records,
    build_dataset,
    clean_record,
    filter_records,
    load_raw_dataset,
    main,
    normalize_severity,
    parse_cve_description,
    read_jsonl,
    run_pipeline,
    split_examples,
    to_chat_messages,
    to_example,
    to_prompt_messages,
    write_jsonl,
)
from lora_bench.data.schema import FixDiffExample


def load_fixture() -> list[dict]:
    # Reads the same packaged sample_records.json the CLI's --dry-run path
    # reads (via _load_fixture_records) -- one copy of the sample data, not
    # a separate tests/fixtures/ copy that could silently drift from it.
    return _load_fixture_records()


def make_raw(**overrides) -> dict:
    base = {
        "cve_id": "CVE-2099-0000",
        "hash": "deadbeef",
        "repo_url": "https://github.com/example/repo",
        "cve_description": "[{'lang': 'en', 'value': 'desc'}]",
        "severity": "HIGH",
        "cwe_id": "CWE-1",
        "cwe_name": "Some Weakness",
        "language": "Python",
        "vulnerable_code": "a" * 30,
        "fixed_code": "b" * 30,
        "diff_with_context": "diff --git a b",
    }
    base.update(overrides)
    return base


# --- parse_cve_description ---------------------------------------------


def test_parse_cve_description_python_repr_list():
    raw = "[{'lang': 'en', 'value': 'Some CVE text'}]"
    assert parse_cve_description(raw) == "Some CVE text"


def test_parse_cve_description_prefers_english_entry():
    raw = "[{'lang': 'fr', 'value': 'texte'}, {'lang': 'en', 'value': 'text'}]"
    assert parse_cve_description(raw) == "text"


def test_parse_cve_description_plain_string_fallback():
    raw = "just a plain description, not a list repr"
    assert parse_cve_description(raw) == raw


def test_parse_cve_description_empty():
    assert parse_cve_description("") == ""
    assert parse_cve_description(None) == ""


# --- normalize_severity --------------------------------------------------


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("HIGH", "HIGH"),
        ("medium", "MEDIUM"),
        ("nan", "UNKNOWN"),
        (None, "UNKNOWN"),
        ("", "UNKNOWN"),
        ("CRITICAL", "CRITICAL"),
        ("bogus", "UNKNOWN"),
    ],
)
def test_normalize_severity(raw, expected):
    assert normalize_severity(raw) == expected


# --- clean_record ---------------------------------------------------------


def test_clean_record_valid_passes():
    cfg = DataConfig()
    rec, reason = clean_record(make_raw(), cfg)
    assert reason is None
    assert rec is not None
    assert rec["cve_id"] == "CVE-2099-0000"
    assert rec["severity"] == "HIGH"


def test_clean_record_drops_empty_code():
    cfg = DataConfig()
    assert clean_record(make_raw(vulnerable_code=""), cfg) == (None, DropReason.EMPTY_CODE)
    assert clean_record(make_raw(fixed_code="   "), cfg) == (None, DropReason.EMPTY_CODE)


def test_clean_record_drops_disallowed_language():
    cfg = DataConfig()
    assert clean_record(make_raw(language="Ruby"), cfg) == (None, DropReason.DISALLOWED_LANGUAGE)


def test_clean_record_drops_too_long():
    cfg = DataConfig(max_chars=100)
    assert clean_record(make_raw(vulnerable_code="a" * 200), cfg) == (None, DropReason.TOO_LONG)


def test_clean_record_drops_combined_too_long_even_when_each_field_is_individually_fine():
    # Regression for the max_chars/max_seq_len mismatch in ADR-0003: two
    # fields each comfortably under max_chars can still combine into more
    # code than the model's sequence budget allows.
    cfg = DataConfig(max_chars=2000, max_combined_chars=3000, min_chars=20)
    # each field < 2000 (max_chars), but their sum 3200 > 3000 (max_combined_chars)
    rec = make_raw(vulnerable_code="a" * 1600, fixed_code="b" * 1600)
    assert clean_record(rec, cfg) == (None, DropReason.COMBINED_TOO_LONG)


def test_clean_record_per_field_max_chars_still_binds_independently():
    # max_combined_chars doesn't replace max_chars -- a single oversized
    # field is still dropped even if a generous combined budget would allow it.
    cfg = DataConfig(max_chars=100, max_combined_chars=1_000_000, min_chars=20)
    rec = make_raw(vulnerable_code="a" * 150, fixed_code="b" * 30)
    assert clean_record(rec, cfg) == (None, DropReason.TOO_LONG)


def test_clean_record_drops_too_short():
    cfg = DataConfig(min_chars=50)
    rec, reason = clean_record(make_raw(vulnerable_code="a" * 10, fixed_code="b" * 10), cfg)
    assert (rec, reason) == (None, DropReason.TOO_SHORT)


def test_clean_record_drops_noop_pair_by_default():
    cfg = DataConfig()
    same = "identical code\n" * 3
    assert clean_record(make_raw(vulnerable_code=same, fixed_code=same), cfg) == (
        None,
        DropReason.NOOP_PAIR,
    )


def test_clean_record_keeps_noop_pair_when_disabled():
    cfg = DataConfig(drop_noop_pairs=False)
    same = "identical code\n" * 3
    rec, reason = clean_record(make_raw(vulnerable_code=same, fixed_code=same), cfg)
    assert reason is None
    assert rec is not None


def test_clean_record_defaults_missing_cwe():
    cfg = DataConfig()
    rec, reason = clean_record(make_raw(cwe_id=None, cwe_name=None), cfg)
    assert reason is None
    assert rec is not None
    assert rec["cwe_id"] == "UNKNOWN"
    assert rec["cwe_name"] == "unspecified weakness"


def test_clean_record_drops_missing_identifiers():
    cfg = DataConfig()
    assert clean_record(make_raw(cve_id=None), cfg) == (None, DropReason.MISSING_IDENTIFIER)
    assert clean_record(make_raw(hash=None), cfg) == (None, DropReason.MISSING_IDENTIFIER)
    assert clean_record(make_raw(repo_url=None), cfg) == (None, DropReason.MISSING_IDENTIFIER)


_TEXT_FIELDS = ["vulnerable_code", "fixed_code", "language", "cve_id", "hash", "repo_url"]


@pytest.mark.parametrize("bad_value", [float("nan"), 3.14, 42, ["a", "b"], {"x": 1}])
@pytest.mark.parametrize("field", _TEXT_FIELDS)
def test_clean_record_drops_non_string_typed_fields_instead_of_crashing(field, bad_value):
    # Reproduces the pre-fix crash: a non-string value in a field the
    # pipeline treats as text (e.g. a float from an upstream column that
    # wasn't stringified, the same way `severity` sometimes arrives as the
    # literal string "nan" instead of a real NaN) must not raise.
    rec, reason = clean_record(make_raw(**{field: bad_value}), DataConfig())
    assert rec is None
    assert reason == DropReason.INVALID_FIELD_TYPE


def test_clean_record_coerces_non_string_descriptive_fields_instead_of_dropping():
    # cwe_id/cwe_name/diff are metadata, not join keys or training-critical
    # content, so a wrong type there is coerced with str() rather than
    # treated as a broken row.
    raw = make_raw(cwe_id=120, cwe_name=None, diff_with_context=["a", "b"])
    rec, reason = clean_record(raw, DataConfig())
    assert reason is None
    assert rec is not None
    assert rec["cwe_id"] == "120"
    assert rec["cwe_name"] == "unspecified weakness"
    assert rec["diff"] == "['a', 'b']"


# --- filter_records (against the bundled fixture) -------------------------


def test_filter_records_against_fixture_default_config():
    cfg = DataConfig()
    raw = load_fixture()
    cleaned, drop_counts = filter_records(raw, cfg)
    kept_ids = {r["cve_id"] for r in cleaned}

    # Fixture is built so exactly these 10 survive: a clean Python, C, and
    # JavaScript row, a Java row with missing cwe/severity metadata
    # (exercises the UNKNOWN-defaulting path), and six more valid rows (one
    # per default-allowlisted language) added so the bundled fixture is
    # large enough to produce non-empty val/test splits under the default
    # ratios -- see split_examples' empty-split guard. The rest are
    # deliberately invalid: an exact duplicate, a no-op diff, an empty-code
    # row, a disallowed language (Ruby), an oversized blob, and an
    # undersized pair.
    assert kept_ids == {
        "CVE-2023-0001",
        "CVE-2023-0002",
        "CVE-2023-0003",
        "CVE-2023-0009",
        "CVE-2024-1001",
        "CVE-2024-1002",
        "CVE-2024-1003",
        "CVE-2024-1004",
        "CVE-2024-1005",
        "CVE-2024-1006",
    }
    assert len(cleaned) == 10  # confirms the exact duplicate was deduped, not just filtered
    assert drop_counts == {
        DropReason.DUPLICATE.value: 1,
        DropReason.NOOP_PAIR.value: 1,
        DropReason.EMPTY_CODE.value: 1,
        DropReason.DISALLOWED_LANGUAGE.value: 1,
        DropReason.TOO_LONG.value: 1,
        DropReason.TOO_SHORT.value: 1,
    }


def test_filter_records_normalizes_unknown_metadata():
    cfg = DataConfig()
    cleaned, _ = filter_records(load_fixture(), cfg)
    by_id = {r["cve_id"]: r for r in cleaned}

    assert by_id["CVE-2023-0002"]["severity"] == "UNKNOWN"  # source had literal "nan"
    rec9 = by_id["CVE-2023-0009"]
    assert rec9["severity"] == "UNKNOWN"
    assert rec9["cwe_id"] == "UNKNOWN"
    assert rec9["cwe_name"] == "unspecified weakness"
    # non-list-repr description (fixture's CVE-2023-0009) falls back to the
    # raw string unchanged rather than raising or mangling it
    assert rec9["cve_description"] == (
        "not a python-repr list, just a plain string, "
        "to test the parse_cve_description fallback path"
    )


def test_filter_records_respects_max_examples_deterministically():
    cfg = DataConfig(max_examples=2, seed=7)
    raw = load_fixture()
    first, _ = filter_records(raw, cfg)
    second, _ = filter_records(raw, cfg)
    assert len(first) == 2
    assert [r["cve_id"] for r in first] == [r["cve_id"] for r in second]


def test_filter_records_cap_does_not_inflate_drop_counts():
    # Rows removed by the max_examples cap are a deliberate size-budget
    # choice, not a data-quality drop, so they must not show up in
    # drop_counts (which would otherwise conflate the two).
    cfg = DataConfig(max_examples=1, seed=1)
    _, drop_counts = filter_records(load_fixture(), cfg)
    assert sum(drop_counts.values()) == 6  # same 6 quality-drops as the uncapped run above


def test_filter_records_removes_an_exact_duplicate():
    row = make_raw()
    cleaned, drop_counts = filter_records([row, dict(row)], DataConfig(max_examples=None))
    assert len(cleaned) == 1
    assert drop_counts == {DropReason.DUPLICATE.value: 1}


def test_filter_records_preserves_distinct_files_from_one_fix_commit():
    first = make_raw(vulnerable_code="a" * 30, fixed_code="b" * 30, diff_with_context="a -> b")
    second = make_raw(vulnerable_code="c" * 30, fixed_code="d" * 30, diff_with_context="c -> d")
    cleaned, drop_counts = filter_records([first, second], DataConfig(max_examples=None))
    assert len(cleaned) == 2
    assert not drop_counts


def test_follow_up_commits_survive_and_stay_in_one_split():
    rows = [
        make_raw(hash="first", vulnerable_code="a" * 30, fixed_code="b" * 30),
        make_raw(hash="follow-up", vulnerable_code="c" * 30, fixed_code="d" * 30),
    ]
    siblings, drop_counts = build_dataset(rows, DataConfig(max_examples=None))
    fillers = _dummy_examples(20)
    train, val, test = split_examples(siblings + fillers, DataConfig())
    containing = [
        split for split in (train, val, test) if any(e.cve_id == "CVE-2099-0000" for e in split)
    ]
    assert not drop_counts
    assert len(siblings) == 2
    assert len(containing) == 1
    assert sum(e.cve_id == "CVE-2099-0000" for e in containing[0]) == 2


# --- to_example / build_dataset -------------------------------------------


def test_to_example_builds_instruction_and_fields():
    cfg = DataConfig()
    cleaned, reason = clean_record(
        make_raw(language="Python", cve_id="CVE-1-1", cwe_id="CWE-9", cwe_name="Foo"), cfg
    )
    assert reason is None
    ex = to_example(cleaned)
    assert isinstance(ex, FixDiffExample)
    # cve_id is kept as metadata (used for the group-aware split and
    # failure-case analysis) but deliberately NOT embedded in the prompt
    # text itself -- see ADR-0005.
    assert ex.cve_id == "CVE-1-1"
    assert "CVE-1-1" not in ex.instruction
    assert "Python" in ex.instruction
    assert "CWE-9" in ex.instruction
    assert ex.input == cleaned["vulnerable_code"]
    assert ex.output == cleaned["fixed_code"]


def test_build_dataset_end_to_end_on_fixture():
    cfg = DataConfig()
    examples, drop_counts = build_dataset(load_fixture(), cfg)
    assert len(examples) == 10
    assert all(isinstance(e, FixDiffExample) for e in examples)
    assert sum(drop_counts.values()) == 6


def test_to_chat_messages_shape_and_content():
    cfg = DataConfig()
    cleaned, reason = clean_record(make_raw(language="Python"), cfg)
    assert reason is None
    ex = to_example(cleaned)

    messages = to_chat_messages(ex)

    assert messages == [
        {"role": "user", "content": f"{ex.instruction}\n\n{ex.input}"},
        {"role": "assistant", "content": ex.output},
    ]
    # the model's target (the fix) is the assistant turn, not folded into
    # the prompt -- this is what training will teach the model to produce
    assert messages[1]["content"] == ex.output
    assert ex.output not in messages[0]["content"]


def test_to_prompt_messages_is_the_user_turn_only():
    cfg = DataConfig()
    cleaned, reason = clean_record(make_raw(language="Python"), cfg)
    assert reason is None
    ex = to_example(cleaned)

    assert to_prompt_messages(ex) == to_chat_messages(ex)[:1]
    assert to_prompt_messages(ex) == [
        {"role": "user", "content": f"{ex.instruction}\n\n{ex.input}"}
    ]
    # no assistant turn -- this is what gets asked, not what gets taught
    assert all(m["role"] != "assistant" for m in to_prompt_messages(ex))


@pytest.mark.network
def test_prompt_is_a_training_prefix():
    """What the model is asked at benchmark time must be a genuine prefix of
    what it was trained on.

    Before to_prompt_messages existed, the notebook built this slice inline
    (to_chat_messages(example)[:1]) in a cell that cannot be unit-tested. This
    is the invariant that slice was supposed to preserve: render the full
    training conversation and the inference-only prompt with the SAME
    tokenizer and chat template, and the training rendering must start with
    the inference rendering plus the generation prompt -- i.e. everything the
    model is asked at benchmark time is exactly what it saw at training time,
    with nothing added, removed, or reordered in between.
    """
    from transformers import AutoTokenizer

    from lora_bench.config import Config

    cfg = DataConfig()
    cleaned, reason = clean_record(make_raw(language="Python"), cfg)
    assert reason is None
    ex = to_example(cleaned)

    tokenizer = AutoTokenizer.from_pretrained(Config().model.base_model)
    training_text = tokenizer.apply_chat_template(to_chat_messages(ex), tokenize=False)
    inference_text = tokenizer.apply_chat_template(
        to_prompt_messages(ex), tokenize=False, add_generation_prompt=True
    )
    assert training_text.startswith(inference_text)


# --- split_examples ---------------------------------------------------------


def _dummy_examples(n: int) -> list[FixDiffExample]:
    return [
        FixDiffExample(
            example_id="ex-0001",
            cve_id=f"CVE-X-{i}",
            cwe_id="CWE-0",
            cwe_name="n/a",
            severity="UNKNOWN",
            language="Python",
            repo_url="https://example.com/r",
            commit_hash=f"hash{i}",
            instruction="do it",
            input=f"in{i}",
            output=f"out{i}",
            diff="",
        )
        for i in range(n)
    ]


def test_split_examples_sizes_and_full_coverage():
    cfg = DataConfig(train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=1)
    examples = _dummy_examples(20)
    train, val, test = split_examples(examples, cfg)
    assert len(train) == 16
    assert len(val) == 2
    assert len(test) == 2
    all_ids = [e.cve_id for e in train + val + test]
    assert sorted(all_ids) == sorted(e.cve_id for e in examples)
    assert len(set(all_ids)) == 20  # no example duplicated across splits


def test_split_examples_deterministic_for_same_seed():
    cfg = DataConfig(seed=123)
    examples = _dummy_examples(20)
    a = split_examples(examples, cfg)
    b = split_examples(examples, cfg)
    assert [e.cve_id for e in a[0]] == [e.cve_id for e in b[0]]
    assert [e.cve_id for e in a[1]] == [e.cve_id for e in b[1]]
    assert [e.cve_id for e in a[2]] == [e.cve_id for e in b[2]]


def _grouped_examples(n_groups: int, seed: int) -> list[FixDiffExample]:
    """Synthetic examples with varied group sizes (some CVEs span several
    rows, most don't) -- unlike _dummy_examples' all-unique cve_ids, this
    is what actually exercises the group-aware split's group-packing logic.
    """
    rng = random.Random(seed)
    examples = []
    for g in range(n_groups):
        size = rng.choice([1, 1, 1, 1, 2, 2, 3])
        for i in range(size):
            examples.append(
                FixDiffExample(
                    example_id="ex-0002",
                    cve_id=f"CVE-{g}",
                    cwe_id="CWE-0",
                    cwe_name="n/a",
                    severity="UNKNOWN",
                    language="Python",
                    repo_url=f"https://example.com/r{g}",
                    commit_hash=f"h{g}-{i}",
                    instruction="x",
                    input=f"in{g}-{i}",
                    output=f"out{g}-{i}",
                    diff="",
                )
            )
    return examples


def _heavy_tailed_grouped_examples(
    seed: int, n_singletons: int = 280, big_sizes: tuple = ()
) -> list[FixDiffExample]:
    """Synthetic examples with realistic heavy-tailed group-size skew: mostly
    singletons, plus a handful of groups one-to-two orders of magnitude
    larger. This is the shape that actually occurs here: filter_records'
    exact-content dedup preserves distinct changed-file rows, so a single
    CVE fixed across 40 files can form a single 40-row group.

    _grouped_examples above only ever draws sizes up to 3 -- comfortably
    within noise for the greedy split, and unable to exercise the failure
    mode largest-first ordering exists to fix: a single large group landing
    wherever an arbitrary shuffle puts it and overshooting its split's
    target with nothing later able to compensate. Before largest-first
    sorting was added to split_examples, this exact shape (280 singletons +
    6 groups of 60-200 rows) measured a worst-case realized-ratio deviation
    of 0.102 across 10 seeds, and a related one-dominant-group shape
    (300 singletons + 1 group of 700) measured 0.192 -- both collapse to
    0.000 after the fix (see this module's tolerance test below and
    ADR-0004's "Measured ratio tolerance" section).
    """
    rng = random.Random(seed)
    if not big_sizes:
        big_sizes = tuple(rng.randint(60, 200) for _ in range(6))
    examples = []
    for g in range(n_singletons):
        examples.append(
            FixDiffExample(
                example_id="ex-0003",
                cve_id=f"CVE-s{g}",
                cwe_id="CWE-0",
                cwe_name="n/a",
                severity="UNKNOWN",
                language="Python",
                repo_url=f"https://example.com/rs{g}",
                commit_hash=f"hs{g}",
                instruction="x",
                input=f"ins{g}",
                output=f"outs{g}",
                diff="",
            )
        )
    for g, size in enumerate(big_sizes):
        for i in range(size):
            examples.append(
                FixDiffExample(
                    example_id="ex-0004",
                    cve_id=f"CVE-big{g}",
                    cwe_id="CWE-0",
                    cwe_name="n/a",
                    severity="UNKNOWN",
                    language="Python",
                    repo_url=f"https://example.com/rbig{g}",
                    commit_hash=f"hbig{g}-{i}",
                    instruction="x",
                    input=f"inbig{g}-{i}",
                    output=f"outbig{g}-{i}",
                    diff="",
                )
            )
    return examples


def test_split_examples_never_splits_a_group_across_sets():
    examples = _grouped_examples(n_groups=150, seed=1)
    cfg = DataConfig(seed=1)
    train, val, test = split_examples(examples, cfg)

    train_ids = {e.cve_id for e in train}
    val_ids = {e.cve_id for e in val}
    test_ids = {e.cve_id for e in test}
    assert not (train_ids & val_ids)
    assert not (train_ids & test_ids)
    assert not (val_ids & test_ids)
    # every example still lands somewhere, exactly once
    assert len(train) + len(val) + len(test) == len(examples)


def test_split_examples_raises_on_empty_split_with_positive_ratio():
    # A handful of examples with round() collapsing val/test to zero must
    # not silently succeed -- that's a fine-tune with no validation signal
    # and no error to say why.
    cfg = DataConfig(train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=1)
    examples = _dummy_examples(4)
    with pytest.raises(ValueError, match="came out empty"):
        split_examples(examples, cfg)


def test_split_examples_allows_empty_split_when_its_ratio_is_zero():
    cfg = DataConfig(train_ratio=0.5, val_ratio=0.5, test_ratio=0.0, seed=1)
    examples = _dummy_examples(4)
    train, val, test = split_examples(examples, cfg)
    assert test == []  # empty, but ratio was 0 -- not an error
    assert train and val  # sanity: the other two splits did get examples


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_split_examples_ratios_stay_within_tolerance(seed):
    # Group sizes vary, so exact target ratios aren't achievable -- but with
    # largest-first ordering, measured worst deviation on this fixture
    # (200 groups, sizes 1/1/1/1/2/2/3) across these 5 seeds is 0.002, so
    # 0.01 is a tight band the current implementation actually earns, not
    # the old 0.05 (which was loose enough to pass even the pre-fix,
    # shuffle-order-only heuristic on this small-group-size fixture -- see
    # test_split_examples_ratios_stay_within_tolerance_under_group_size_skew
    # for the realistic-skew case that fixture couldn't exercise).
    examples = _grouped_examples(n_groups=200, seed=seed)
    cfg = DataConfig(train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=seed)
    train, val, test = split_examples(examples, cfg)
    total = len(examples)

    assert abs(len(train) / total - 0.8) <= 0.01
    assert abs(len(val) / total - 0.1) <= 0.01
    assert abs(len(test) / total - 0.1) <= 0.01


@pytest.mark.parametrize("seed", list(range(1, 11)))
def test_split_examples_ratios_stay_within_tolerance_under_group_size_skew(seed):
    # Regression for the largest-first ordering fix: with realistic
    # heavy-tailed group sizes (mostly singletons, a handful of groups
    # 60-200 rows), the pre-fix shuffle-order-only heuristic measured a
    # worst-case deviation of 0.102 across 10 seeds on this exact shape.
    # After largest-first sorting, measured worst deviation across the same
    # 10 seeds is 0.0007 -- 0.01 is a tight band the fix actually earns.
    examples = _heavy_tailed_grouped_examples(seed)
    cfg = DataConfig(train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=seed)
    train, val, test = split_examples(examples, cfg)
    total = len(examples)

    assert abs(len(train) / total - 0.8) <= 0.01
    assert abs(len(val) / total - 0.1) <= 0.01
    assert abs(len(test) / total - 0.1) <= 0.01


@pytest.mark.parametrize("seed", list(range(1, 11)))
def test_split_examples_ratios_stay_within_tolerance_with_one_dominant_group(seed):
    # A second realistic skew shape: mostly singletons plus a single very
    # large group (300 singletons + one 700-row group -- e.g. a CVE fixed
    # across 700 changed files/commits). Pre-fix, this measured a worst-case
    # deviation of 0.192 across 10 seeds (test split at 1.5% or 20% instead
    # of the 10% target, depending on seed) -- exactly the "can't report a
    # number off this split" case the review flagged. After largest-first
    # sorting, measured deviation across the same 10 seeds is 0.000, because
    # the 300 remaining singletons give the greedy exact fine-grained control
    # once the one large group is placed.
    examples = _heavy_tailed_grouped_examples(seed, n_singletons=300, big_sizes=(700,))
    cfg = DataConfig(train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=seed)
    train, val, test = split_examples(examples, cfg)
    total = len(examples)

    assert abs(len(train) / total - 0.8) <= 0.01
    assert abs(len(val) / total - 0.1) <= 0.01
    assert abs(len(test) / total - 0.1) <= 0.01


def test_split_examples_cannot_balance_a_group_larger_than_a_splits_target():
    # Honest residual, not a bug: grouping guarantees zero cross-split
    # leakage (test_split_examples_never_splits_a_group_across_sets), but it
    # cannot also guarantee exact ratios when a single group is larger than
    # an entire split's target -- e.g. a 950-of-1000-row CVE must overshoot
    # whichever split it lands in, since no split can be asked to both take
    # the whole group and stay near its ~10%/80% target. This is inherent to
    # splitting at the group level at all, not something largest-first
    # ordering (or any ordering) can fix -- documented here so it doesn't
    # read as an unnoticed gap.
    examples = [
        FixDiffExample(
            f"ex-huge-{i}",
            "CVE-huge",
            "CWE-0",
            "n/a",
            "UNKNOWN",
            "Python",
            "https://r",
            f"h{i}",
            "x",
            "in",
            "out",
            "",
        )
        for i in range(950)
    ] + [
        FixDiffExample(
            f"ex-0006-{g}",
            f"CVE-s{g}",
            "CWE-0",
            "n/a",
            "UNKNOWN",
            "Python",
            "https://r",
            f"hs{g}",
            "x",
            "in",
            "out",
            "",
        )
        for g in range(50)
    ]
    cfg = DataConfig(train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=1)
    train, val, test = split_examples(examples, cfg)

    # The 950-row group lands wholly in one split (never divided -- the
    # leakage guarantee still holds)...
    huge_split_sizes = [len([e for e in s if e.cve_id == "CVE-huge"]) for s in (train, val, test)]
    assert sorted(huge_split_sizes) == [0, 0, 950]
    # ...but that split's realized ratio necessarily overshoots its 80%/10%
    # target by a wide margin -- not within the 0.01 band the tests above
    # assert for realistic (no single dominant-over-target group) data.
    total = len(examples)
    worst = max(
        abs(len(train) / total - 0.8), abs(len(val) / total - 0.1), abs(len(test) / total - 0.1)
    )
    assert worst > 0.1


# --- load_raw_dataset (network call itself is mocked out) -----------------


def test_load_raw_dataset_passes_through_revision(monkeypatch):
    captured = {}
    fake_rows = [make_raw(cve_id="CVE-A"), make_raw(cve_id="CVE-B")]

    def fake_load_dataset(name, split, revision):
        captured["name"] = name
        captured["split"] = split
        captured["revision"] = revision
        return fake_rows

    monkeypatch.setattr("datasets.load_dataset", fake_load_dataset)

    rows = list(load_raw_dataset("some/dataset", "train", revision="deadbeef123"))
    assert rows == fake_rows
    assert captured == {"name": "some/dataset", "split": "train", "revision": "deadbeef123"}


def test_load_raw_dataset_raises_on_missing_schema_column(monkeypatch):
    bad_row = make_raw()
    del bad_row["vulnerable_code"]  # simulate an upstream column rename/removal

    monkeypatch.setattr("datasets.load_dataset", lambda name, split, revision: [bad_row])

    with pytest.raises(ValueError, match="vulnerable_code"):
        list(load_raw_dataset("some/dataset", "train"))


def test_load_raw_dataset_empty_source_yields_nothing(monkeypatch):
    monkeypatch.setattr("datasets.load_dataset", lambda name, split, revision: [])
    assert list(load_raw_dataset("some/dataset", "train")) == []


def test_default_data_config_pins_a_real_looking_revision():
    # Guards against "revision: None" (follows branch head, defeating the
    # point) or an invented placeholder slipping back in.
    revision = DataConfig().revision
    assert isinstance(revision, str)
    assert len(revision) == 40  # a full git commit SHA, not a branch name
    assert all(c in "0123456789abcdef" for c in revision)


# --- manifest ---------------------------------------------------------------


def test_run_pipeline_writes_a_manifest_with_expected_shape(tmp_path):
    cfg = Config()
    stats = run_pipeline(cfg, load_fixture(), tmp_path)

    manifest_path = tmp_path / "manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert "generated_at" in manifest
    assert manifest["lora_bench_version"]
    assert "git_sha" in manifest  # value may legitimately be None outside a git checkout

    assert manifest["config"]["data"]["dataset_name"] == cfg.data.dataset_name
    assert manifest["config"]["data"]["revision"] == cfg.data.revision
    assert manifest["config"]["model"]["base_model"] == cfg.model.base_model
    assert manifest["config"]["lora"]["r"] == cfg.lora.r

    counts = manifest["counts"]
    assert counts == {
        "total": stats["total"],
        "train": stats["train"],
        "val": stats["val"],
        "test": stats["test"],
    }
    assert counts["total"] == counts["train"] + counts["val"] + counts["test"]
    assert manifest["drop_counts"] == stats["drop_counts"]


# --- .env loading ------------------------------------------------------------


def test_load_env_file_populates_hf_token_from_dotenv(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("HF_TOKEN=test-token-value\n", encoding="utf-8")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.chdir(tmp_path)
    try:
        _load_env_file()
        assert os.environ.get("HF_TOKEN") == "test-token-value"
    finally:
        monkeypatch.delenv("HF_TOKEN", raising=False)


def test_load_env_file_is_a_noop_without_a_dotenv_file(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.chdir(tmp_path)
    _load_env_file()  # must not raise just because no .env exists here
    assert "HF_TOKEN" not in os.environ


# --- main() / CLI -----------------------------------------------------------


def test_main_dry_run_succeeds_and_returns_zero(tmp_path, capsys):
    exit_code = main(["--dry-run", "--out-dir", str(tmp_path)])
    assert exit_code == 0
    assert (tmp_path / "train.jsonl").exists()
    assert (tmp_path / "val.jsonl").exists()
    assert (tmp_path / "test.jsonl").exists()
    assert (tmp_path / "manifest.json").exists()

    out = capsys.readouterr().out
    assert "Wrote 10 examples" in out
    assert "manifest.json" in out


def test_main_returns_nonzero_below_min_examples(tmp_path, capsys):
    # The fixture yields exactly 10 examples under default filtering (see
    # test_filter_records_against_fixture_default_config) -- 11 is
    # unreachable, so this exercises the --min-examples floor specifically,
    # distinct from the true-zero-yield path exercised below.
    exit_code = main(["--dry-run", "--min-examples", "11", "--out-dir", str(tmp_path)])
    assert exit_code == 1
    assert "ERROR" in capsys.readouterr().err


def test_main_returns_nonzero_cleanly_on_total_filtering_collapse(tmp_path, capsys):
    # Every fixture row gets dropped (no allowlisted language matches),
    # which makes split_examples' empty-split guard raise ValueError before
    # main() ever reaches its --min-examples check. main() must still exit
    # 1 with a clean stderr message, not propagate a raw traceback -- the
    # two "pipeline produced nothing" failure modes should look the same to
    # an operator, e.g. someone watching a Colab run's output.
    config_path = tmp_path / "impossible.yaml"
    config_path.write_text("data:\n  languages: [Rust]\n", encoding="utf-8")

    exit_code = main(
        ["--dry-run", "--config", str(config_path), "--out-dir", str(tmp_path / "out")]
    )
    assert exit_code == 1
    assert "ERROR" in capsys.readouterr().err


# --- write_jsonl / read_jsonl ------------------------------------------------


def test_jsonl_round_trip(tmp_path):
    examples = _dummy_examples(3)
    path = tmp_path / "out.jsonl"
    write_jsonl(examples, path)

    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3

    loaded = read_jsonl(path)
    assert [e.to_dict() for e in loaded] == [e.to_dict() for e in examples]


# ------------------------------------------------------- example_id (Day 3)


def _raw_rows(n: int) -> list[dict]:
    """n distinct raw rows that all survive clean_record."""
    return [
        {
            "cve_id": f"CVE-2021-{i:04d}",
            "cve_description": "desc",
            "cwe_id": "CWE-79",
            "cwe_name": "XSS",
            "severity": "HIGH",
            "language": "Python",
            "repo_url": "https://github.com/o/r",
            "hash": f"commit{i}",
            "vulnerable_code": f"def f_{i}():\n    return eval(x)\n",
            "fixed_code": f"def f_{i}():\n    return literal_eval(x)\n",
            "diff_with_context": f"--- a\n+++ b\n@@ -1 +1 @@ {i}\n",
        }
        for i in range(n)
    ]


def test_example_id_is_unique_across_a_produced_split():
    """cve_id cannot serve as the key -- one CVE spans many changed-file
    rows -- so the benchmark needs a genuinely per-row id to pair variants."""
    cfg = DataConfig(max_examples=None)
    cleaned, _ = filter_records(_raw_rows(40), cfg)
    examples = [to_example(rec) for rec in cleaned]
    ids = [e.example_id for e in examples]
    assert len(ids) == len(examples)
    assert len(set(ids)) == len(ids)


def test_example_id_is_stable_across_two_identical_runs():
    """Deterministic, so a re-run of data prep at the same pinned dataset
    revision reproduces the same ids and old benchmark records stay joinable."""
    cfg = DataConfig(max_examples=None)
    first = [to_example(r).example_id for r in filter_records(_raw_rows(20), cfg)[0]]
    second = [to_example(r).example_id for r in filter_records(_raw_rows(20), cfg)[0]]
    assert first == second


def test_example_id_distinguishes_rows_that_share_a_cve():
    """The exact case cve_id gets wrong: one CVE, several changed files."""
    base = _raw_rows(1)[0]
    rows = [
        dict(
            base,
            hash="c1",
            vulnerable_code="def alpha():\n    return eval(user_input)\n",
            fixed_code="def alpha():\n    return literal_eval(user_input)\n",
        ),
        dict(
            base,
            hash="c2",
            vulnerable_code="def beta():\n    return eval(other_input)\n",
            fixed_code="def beta():\n    return literal_eval(other_input)\n",
        ),
    ]
    cleaned, _ = filter_records(rows, DataConfig(max_examples=None))
    examples = [to_example(rec) for rec in cleaned]
    assert len({e.cve_id for e in examples}) == 1
    assert len({e.example_id for e in examples}) == 2


def test_from_dict_rejects_unknown_field():
    payload = to_example(
        filter_records(_raw_rows(1), DataConfig(max_examples=None))[0][0]
    ).to_dict()
    payload["surprise"] = 1
    with pytest.raises(ValueError, match="unknown FixDiffExample field"):
        FixDiffExample.from_dict(payload)


def test_from_dict_points_at_data_prep_when_example_id_is_missing():
    """Pre-example_id jsonl files must fail with a fix, not a bare TypeError."""
    payload = to_example(
        filter_records(_raw_rows(1), DataConfig(max_examples=None))[0][0]
    ).to_dict()
    del payload["example_id"]
    with pytest.raises(ValueError, match="re-run data prep"):
        FixDiffExample.from_dict(payload)


def test_example_id_round_trips_through_to_dict():
    example = to_example(filter_records(_raw_rows(1), DataConfig(max_examples=None))[0][0])
    assert FixDiffExample.from_dict(example.to_dict()) == example
