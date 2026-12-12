# Architecture Decision Records

Dated entries for decisions that deviate from, or materially specialize,
the project's default stack (PyTorch, PEFT/QLoRA, bitsandbytes, llama.cpp
or vLLM, Colab free T4 — see the project brief). Each entry: date, decision,
why, and what alternatives were considered and rejected.

## ADR-0001 — Base model: Qwen2.5-Coder-1.5B-Instruct

**Date:** 2026-08-22 (Day 1)

**Decision:** Use `Qwen/Qwen2.5-Coder-1.5B-Instruct` as the base model for
the Day 2 LoRA/QLoRA fine-tune.

**Why:**
- **License friction.** Apache-2.0, no gated-license click-through on
  Hugging Face. A one-shot Colab notebook that stops mid-run on an
  "accept this model's license" wall is a real failure mode for the
  no-babysitting requirement; Qwen2.5-Coder sidesteps it entirely.
- **Domain fit.** It's code-pretrained, which matters directly here: the
  task is reading a vulnerable code snippet and producing a fixed one, not
  general natural-language instruction-following.
- **Size vs. T4 budget.** At 1.5B params, QLoRA fine-tuning, later GGUF
  conversion, and running base/fine-tuned/quantized inference side by side
  all comfortably fit a free-tier T4's ~15GB VRAM with room to spare — this
  buys headroom for the comparison step (loading multiple model variants
  during benchmarking) without a second thought about OOM. A 7B model would
  fit too under 4-bit QLoRA, but leaves much less slack and a longer,
  less-reliable single-session run.

**Alternatives considered:**
- *CodeLlama-7b / StarCoder2-3b* — solid code models, but larger and (for
  StarCoder2) under BigCode OpenRAIL-M, which carries use restrictions;
  rejected mainly on session time/memory headroom, not capability.
- *Phi-3-mini-4k-instruct (3.8B)* — strong general instruct model, MIT
  license, but not code-specialized; rejected in favor of a code-pretrained
  model for this task.
- *Llama-3.2-1B/3B-Instruct* — gated on Hugging Face (requires accepting
  Meta's license and waiting for/using per-account approval), which
  conflicts with a script that should run unattended once started.

**Revisit if:** Day 2's actual fine-tuning run shows this model saturates
too quickly to show a meaningful quality delta, or GGUF conversion (Day 3)
turns out not to support the Qwen2 architecture cleanly in the llama.cpp
version pinned then.

## ADR-0002 — Dataset: `hitoshura25/cvefixes` (Hugging Face mirror of CVEfixes)

**Date:** 2026-08-22 (Day 1)

**Decision:** Source the CVE fix-diff data from the Hugging Face dataset
`hitoshura25/cvefixes`, loaded via `datasets.load_dataset(...)`, rather than
the original CVEfixes SQL dump on Zenodo.

**Why:**
- **Same underlying data, far less plumbing.** `hitoshura25/cvefixes` is a
  pre-flattened, per-row export of the CVEfixes research dataset (Bhandari
  et al., "CVEfixes: Automated Collection of Vulnerabilities and Their
  Fixes from Open-Source Software", PROMISE 2021) — CVE metadata, CWE
  classification, commit info, and `vulnerable_code`/`fixed_code`/
  `diff_with_context` per row — as a single `load_dataset()` call instead of
  downloading a multi-GB SQL dump and writing our own schema/joins to get
  from "database of commits" to "instruction-tuning rows." That plumbing
  would be pure overhead for this project's goal.
- **Colab-friendly.** One dependency (`datasets`), no SQLite wrangling
  inside a notebook cell, no separate multi-GB download step competing with
  the free tier's session/disk limits.
- **License.** Apache-2.0 on the HF dataset card, consistent with reusing
  CVEfixes' own research-use framing. Understand that the *code snippets
  themselves* originate from many different upstream GitHub repos under
  their own individual licenses (see README's dataset attribution note) —
  the dataset wrapper's Apache-2.0 license doesn't relicense the underlying
  source code, only this project's redistribution of the extracted
  fix-commit rows for research/fine-tuning purposes.

**Data-quality findings that directly shaped `DataConfig` defaults**
(qualitative findings from an initial ad-hoc scan of ~3,000 live rows on
2026-08-22; reproduce with `python scripts/scan_dataset.py --limit 3000` —
see also `src/lora_bench/config.py` and `configs/default.yaml`):
- `severity` is frequently the literal string `"nan"` rather than missing —
  normalized to `"UNKNOWN"` (`normalize_severity`), not left as a stray
  string a downstream branch could mis-handle.
- A meaningful fraction of rows have an empty `vulnerable_code` or
  `fixed_code`, or `vulnerable_code == fixed_code` (a no-op diff, e.g. a
  doc-only commit swept in by the source mining) — both dropped
  (`clean_record`, `drop_noop_pairs=True`).
- At least one row's code field is ~55MB — `max_chars` (default 4000) is
  load-bearing, not cosmetic; without it, a single row can dominate a T4
  session's token/time budget.
- Language distribution (3,000-row scan): PHP and C dominate, followed by
  Python/JavaScript/Go/C++/Java in the low hundreds each, with "Other"/
  "Unknown"/"JSON"/"Markdown" buckets that aren't really source code. The
  default `languages` allowlist (`Python, C, C++, JavaScript, Java, Go`)
  keeps the latter out while covering most of the signal.

**Exact drop-reason breakdown (Day 1 hardening pass, 2026-08-22)** — after
`scripts/scan_dataset.py` was rewritten to call the pipeline's own
`clean_record`/`filter_records` instead of keeping its own inline copy of
those checks, a fresh 3,000-row scan through the *current* filtering
pipeline (including `max_combined_chars` from ADR-0003) measured:

```
scanned: 3000
kept by current DataConfig defaults: 746 (24.9%)
dropped by reason:
  disallowed_language: 1240 (41.3%)
  empty_code: 622 (20.7%)
  too_long: 187 (6.2%)
  combined_too_long: 154 (5.1%)
  too_short: 22 (0.7%)
  duplicate: 20 (0.7%)
  noop_pair: 9 (0.3%)
```

Note this isn't directly comparable to the informal "~7% no-op" figure an
earlier (pre-pipeline, ad-hoc) version of this scan reported: that number
measured no-op pairs across *all* scanned rows independently, while this
one measures them *after* a row has already survived every earlier check
in `clean_record`'s sequence (identifiers present, code non-empty,
language allowed, length bounds) — a conditional, not marginal, rate.
Funnel effects like this are exactly why this script was rewritten to call
the pipeline's real `clean_record`/`filter_records` instead of keeping its
own copy of the checks: the two had already silently diverged once.

**Alternatives considered:**
- *Raw CVEfixes Zenodo SQL dump* — the authoritative source, and the
  fallback if the HF mirror ever disappears or diverges, but heavier to
  integrate for no clear benefit at this project's scale (~3k training
  examples, not the full ~13k-row corpus).
- *MoreFixes* (larger, ~29k CVEs mined with an enhanced pipeline) —
  bigger corpus, but no ready-made HF `datasets` loader found at review
  time; would reintroduce the SQL-plumbing cost this ADR is avoiding.
- *BigVul / Devign* — function-level vulnerable/fixed pairs, but not CVE-
  linked fix-diffs specifically, and the mission asks for a CVE fix-diff
  dataset by name.

**Revisit if:** the HF mirror is taken down or found to silently diverge
from the CVEfixes source, or the Day 2 fine-tune needs more than ~13k
available rows can supply after filtering.

**Amendment (2026-08-22, Day 1 hardening pass): pin the dataset revision.**
`load_raw_dataset` originally called `load_dataset(dataset_name,
split=split)` with no `revision`, so it followed the HF repo's branch
head — meaning the training data behind any reported comparison number
could silently change out from under it, which directly contradicts this
ADR's own "revisit if... found to silently diverge" condition by not even
detecting a divergence, let alone reacting to one. `DataConfig.revision`
now defaults to `d4f5c4ea65329d9ccbb8a3b3149e5d06eda5edb2` — the dataset
repo's actual current commit SHA, resolved via
`HfApi().dataset_info("hitoshura25/cvefixes").sha` on 2026-08-22, not an
invented placeholder — and `load_raw_dataset`/`configs/default.yaml`
thread it through. Revisit if the dataset repo is updated with fixes worth
pulling in (bump the pin deliberately, don't just drop it).

## ADR-0003 — Combined character budget instead of raising `max_seq_len`

**Date:** 2026-08-22 (Day 1 hardening pass)

**The bug:** `DataConfig.max_chars` (4000) was applied independently to
`vulnerable_code` and `fixed_code`, so a single surviving example could
carry up to ~8,000 characters of code plus the instruction text, while
`ModelConfig.max_seq_len` (1024 tokens) is the actual training sequence
budget. At an assumed ~3 chars/token for source code, a worst-case
pair needs on the order of 2,400-2,700+ tokens — roughly 2.5x the budget.
Tokenizers truncate from the right, so the part that gets cut in a
teacher-forced training example is the end of the sequence — the `output`
(the fixed code, i.e. the training label). A meaningful share of examples
would have silently taught the model to emit a fix that stops mid-token,
and the Day 4 quality comparison would then be measuring a model trained
on mutilated targets, not a real capability difference. Nothing validated
this relationship and nothing caught it — see docs/REVIEW.md's hardening-pass
notes for how it surfaced.

**Decision:** Add `DataConfig.max_combined_chars` (default 2600) as an
explicit, independently-enforced cap on `len(vulnerable_code) +
len(fixed_code)`, checked in `clean_record` alongside (not instead of) the
existing per-field `max_chars`. `Config.__post_init__` (new — this
invariant spans `data` and `model`, so it can't live in either section's
own validator) rejects any config where `max_combined_chars` plus a fixed
instruction-overhead estimate, divided by a chars-per-token estimate,
exceeds `max_seq_len`. `max_seq_len` itself stays at 1024.

**Why this option over the others:**
- **Vs. raising `max_seq_len`:** covering the *full* per-field worst case
  (2 x 4000 = 8000 chars) would need `max_seq_len` around 2800-3100, roughly
  3x today's value. Sequence-length increases cost T4 memory and step time
  during Day 2's actual fine-tune in a way this repo-side environment has
  no GPU to verify — deciding "it'll still fit" here would be exactly the
  kind of unverified claim the project's hard constraints warn against.
  Leaving `max_seq_len` untouched keeps this a Day-1, non-GPU decision.
- **Vs. uniformly lowering `max_chars`:** to make `2 x max_chars` fit the
  budget without a combined field would mean roughly halving max_chars to
  ~1400 for *both* fields, even in the common case where one field is
  short and the other does the real work (e.g. a one-line vulnerable
  snippet with a more involved fix, or vice versa). That discards
  legitimate, well-balanced examples to guard against a worst case that a
  combined cap already prevents more precisely.
- **Vs. truncating instead of dropping:** truncation reintroduces exactly
  the mid-token-cutoff risk this ADR exists to close, just moved earlier
  in the pipeline instead of left to the tokenizer. Dropping is a smaller
  dataset; truncating is silently corrupted labels. Given the choice, drop.

**The numbers behind `max_combined_chars = 2600`:** solved so that
`(max_combined_chars + INSTRUCTION_OVERHEAD_CHARS_ESTIMATE) /
CHARS_PER_TOKEN_ESTIMATE <= max_seq_len` with margin: at
`CHARS_PER_TOKEN_ESTIMATE = 3.0` (chars/token; at design time, assumed
typical for source code based on general BPE-tokenizer experience, not
yet measured against this project's actual tokenizer/data) and
`INSTRUCTION_OVERHEAD_CHARS_ESTIMATE = 300` (rough pad for
`INSTRUCTION_TEMPLATE`'s text plus chat-template role markers/special
tokens, not measured), `(2600 + 300) / 3.0 ≈ 967` tokens worst case
against a 1024 budget — about 5.6% margin. Both constants are named,
documented as heuristics, and explicitly subordinate to real measurement.
**Correction (2026-08-23, second hardening pass):** `CHARS_PER_TOKEN_ESTIMATE`
was originally documented here as "conservative... demands *more* token
budget than likely needed," on the reasoning that real code tokenizers
typically run *higher* than 3.0 chars/token (~3.5-4.5) on average. That
framing is true of the *typical* case but wrong about what this constant
needs to guard against: see "Measured, not just estimated" below, which
found the *tail* of the real distribution runs *denser* than 3.0
(~2.37 chars/token for the worst example measured), meaning this constant
is a typical-case heuristic the tail can and does breach, not a margin
that only ever over-provisions. `src/lora_bench/config.py`'s comment on
`CHARS_PER_TOKEN_ESTIMATE` was corrected to match.

**Measured, not just estimated:** `scripts/token_budget.py` was run (in a
throwaway environment with `transformers` + `jinja2` installed — not the
repo-side venv, and not committed as a dependency) against a live
2,400-example train split generated by the *current* (fixed) config, using
the real Qwen2.5-Coder-1.5B-Instruct tokenizer and chat template:

```
examples: 2400
tokens -- min: 86  median: 229  p90: 584  p95: 679  p99: 834  max: 1223
exceed max_seq_len (1024): 4 (0.2%)
avg characters lost to right-truncation among those examples: 448
```

For comparison, the *same* 2,400 examples regenerated with the pre-fix
behavior (`max_chars=4000` per field, no combined cap — i.e. simulating
the bug this ADR fixes) measured:

```
examples: 2400
tokens -- min: 90  median: 267  p90: 922  p95: 1227  p99: 1809  max: 4209
exceed max_seq_len (1024): 180 (7.5%)
avg characters lost to right-truncation among those examples: 1412
```

So the fix took truncation-risking examples from 7.5% to 0.2% of the
training set, and cut the average damage per still-affected example from
~1,412 to ~448 characters. It is not a hard 100% guarantee, and the reason
is the *tail*, not the median: the median example in this run tokenized
much better than the 3.0 chars/token estimate assumed (229
median tokens is well under what 3.0 chars/token would predict for a
typical example's length), but `CHARS_PER_TOKEN_ESTIMATE` has to hold for
the *worst* example, not the typical one, and the worst example in this
run (1,223 tokens, against a nominal per-example cap around 2,900 chars —
`max_combined_chars` (2600) plus the instruction-overhead estimate (300))
implies a real worst-case ratio around 2,900 / 1,223 ≈ **2.37 chars/token**
— denser than the 3.0 the heuristic assumes, not sparser. That's the
actual source of the residual: a handful of examples (minified-looking
code, dense low-level syntax, long identifiers/hex/base64 literals — all
plausible in a CVE fix-diff corpus) tokenize at closer to 2.3-2.4
chars/token than the assumed 3.0, so the char-based cap under-restricts
them relative to their real token cost. (An earlier version of this ADR
attributed the residual to the *median* being better than assumed, which
is true but is the wrong causal story — a better-than-assumed median would
imply the bound has slack everywhere, i.e. zero over-budget examples, not
four. The residual comes specifically from the tail being worse than
assumed, not the median being better; see `config.py`'s
`CHARS_PER_TOKEN_ESTIMATE` comment, corrected alongside this.) This
repo-side stage deliberately doesn't depend on the real tokenizer to stay
GPU/Colab-independent, so `CHARS_PER_TOKEN_ESTIMATE = 3.0` remains a
typical-case heuristic that this measurement shows the tail can and does
breach, not a hard conservative bound — `scripts/token_budget.py`'s output
is the authority on the real distribution, this constant is a cheap proxy
for it. The residual 0.2% is a reasonable target for Day 2 to close
directly: once the real tokenizer is available there anyway, an
additional exact filter (`len(tokenizer(...).input_ids) <= max_seq_len`,
not just the char heuristic) is a natural refinement, not a Day-1 gap.

**Revisit if:** Day 2's actual fine-tune shows 1024 tokens is too short
for the fixes worth learning from regardless of the char budget, or the
real tokenizer filter mentioned above turns out to remove enough examples
to matter.

## ADR-0004 — Group-aware train/val/test split, grouped by CVE ID

**Date:** 2026-08-22 (Day 1 hardening pass)

**The bug:** `split_examples` shuffled and sliced at the *row* level. A
single CVE routinely spans several files fixed in one commit, or gets a
follow-up fix commit later. Exact-content deduplication preserves those
genuinely different rows, which share a `cve_id`; row-level random splitting
therefore could put sibling rows of the same CVE — often the same fix,
lightly varied — on both sides of the train/test boundary. Every quality
number Day 4 would report off that test split was inflated by an unknown
amount, and "the fine-tune improved exact-match by X" is the single claim
this whole project exists to make defensibly.

**Decision:** `split_examples` now groups examples by `cve_id` before
splitting and assigns each group wholly to one split, via a deterministic
largest-remaining-need greedy heuristic: shuffle group order (seeded),
stable-sort descending by group size (largest-first, a.k.a.
longest-processing-time-first bin packing), then repeatedly hand the next
group to whichever split is furthest below its target count (ties broken
train > val > test).

**Amendment (2026-08-23, second hardening pass): sort groups largest-first.**
The original version above omitted the largest-first sort — groups were
handed out in shuffled order only. That's fine when group sizes are
roughly uniform, but this dataset's group sizes are heavy-tailed:
exact-content dedup preserves distinct changed-file rows, so a CVE fixed
across 40 files can be a single 40-row group, and a handful of much larger groups
alongside many singletons is the *expected* shape, not a corner case. In
shuffled-only order, a large group lands wherever the shuffle happens to
put it and can overshoot its split's target with nothing later able to
compensate — measured on two synthetic heavy-tailed scenarios (10 seeds
each, target ratios 0.8/0.1/0.1):

```
280 singletons + 6 groups of 60-200 rows:  worst |deviation| = 0.084
300 singletons + 1 group of 700 rows:      worst |deviation| = 0.192
```

(Corrected 2026-08-24: the six-groups figure originally read 0.102, from a
throwaway verification script during development that wasn't run against
byte-identical parameters to the fixture that ultimately shipped as
`_heavy_tailed_grouped_examples`. Re-derived directly against that exact
shipped fixture: 0.0837. The one-dominant-group figure (0.192) already
matched exactly. Neither the fix's correctness nor its post-fix numbers
below were affected — this only corrects a pre-fix reference point.)

A test split that can land at 1.5% or 20% depending on the seed is not one
you can report a number off. Processing groups largest-first fixes this:
place the big groups first, while every split still has room to absorb
one, then let the many small/singleton groups fine-tune the remainder
toward target. Measured on the identical two scenarios after the fix:

```
280 singletons + 6 groups of 60-200 rows:  worst |deviation| = 0.000
300 singletons + 1 group of 700 rows:      worst |deviation| = 0.000
```

This is not a guarantee in general — see the residual note below.

**Why `cve_id` and not `repo_url`:** grouping by `repo_url` instead (or as
well) would additionally guard against a *different*, smaller leak: a repo
with a recurring bug pattern fixed across several distinct CVEs. But at
this project's scale (~3k examples after filtering), some repos
contribute disproportionately many rows — grouping by repo could force
one or two repos' entire contribution into a single split, both distorting
the realized ratios far more than CVE-grouping does and reducing
language/pattern diversity in whichever split loses that repo entirely.
CVE-level grouping directly closes the leak this ADR was written to fix
(rows that are near-duplicates of the *same* fix); residual repo-level
similarity across *different* CVEs is a real but smaller risk, deliberately
left open rather than traded for a bigger diversity/balance cost today.

**Measured ratio tolerance:** exact target ratios aren't achievable once
grouping is in play (group sizes vary), so this is a heuristic, not a
guarantee, and the achievable tolerance depends heavily on the group-size
distribution measured — a fixture that only ever draws small group sizes
cannot demonstrate a property of the general heuristic, only of that
fixture. Two shapes were measured, both after the largest-first fix above:

- ~300-example synthetic data with *small* mixed group sizes (1-3), 5 seeds
  (`test_split_examples_ratios_stay_within_tolerance`): worst realized
  deviation from target across all three splits was 0.002.
- ~900-1100-example synthetic data with *realistic heavy-tailed* group
  sizes (280 singletons + 6 groups of 60-200 rows), 10 seeds
  (`test_split_examples_ratios_stay_within_tolerance_under_group_size_skew`):
  worst deviation 0.0007. A second heavy-tailed shape (300 singletons + one
  700-row group), 10 seeds
  (`test_split_examples_ratios_stay_within_tolerance_with_one_dominant_group`):
  worst deviation 0.000.

All three are asserted at a 0.01 tolerance band in the test suite — tight
enough that it would have failed against the pre-largest-first-fix
behavior (0.084 and 0.192 respectively on the two heavy-tailed shapes
above), not the old 0.05 band, which was loose enough to pass even the
unfixed heuristic on small-group-size data alone.

**The residual this doesn't close:** when a single group is larger than an
entire split's target count, no ordering can prevent that split from
overshooting once it receives that group — e.g. a 950-of-1000-row CVE
must overshoot whichever split it lands in, since satisfying "take the
whole group" and "stay near a ~10% target" are mutually exclusive for that
split. `test_split_examples_cannot_balance_a_group_larger_than_a_splits_target`
documents this directly: the leakage guarantee (no group divided across
splits) still holds, but the realized ratio for the split that receives
the oversized group deviates far outside the 0.01 band above. This is
inherent to group-level splitting, not a defect this ADR's fix leaves
open by oversight; the real dataset's largest observed group (a CVE
touching dozens of files) is far short of the ~10-20% test/val target size
at this project's scale (~3k post-filter examples), so it isn't expected
to bite in practice, but it's worth stating plainly rather than implying
the heuristic is exact.

**Alternatives considered:**
- *Keep row-level splitting, dedup harder instead*: doesn't work — treating
  different files/commits of the same CVE as duplicates loses genuinely
  different training examples rather than fixing the split leak.
- *Group by (repo_url, cve_id) instead of cve_id alone*: rejected as
  redundant — the leak mechanism described above is CVE-level, and this
  wouldn't catch anything CVE-level grouping doesn't already catch, since
  a CVE's sibling rows already share both fields in this dataset.

**Revisit if:** Day 3/4's eval shows evidence of repo-level leakage
mattering in practice (see ADR-0005's note on what that eval should check
for), or a future, much larger dataset changes the diversity/balance
trade-off against repo-grouping.

## ADR-0005 — Drop the CVE ID from the training prompt; keep CWE

**Date:** 2026-08-22 (Day 1 hardening pass)

**Decision:** `INSTRUCTION_TEMPLATE` no longer embeds `{cve_id}`. The
instruction now names only the language and CWE (e.g. "contains a known
security vulnerability (CWE-79: Cross-site Scripting)"), not the specific
CVE identifier. `cve_id` stays a field on `FixDiffExample` — it's still
used for the group-aware split (ADR-0004) and is available for
failure-case analysis in the Day 4 report — it's just not in the text the
model is trained to condition on.

**Why:**
- **Distribution mismatch with the actual use case.** At real inference
  time on an unknown vulnerability, there is no CVE ID to hand the model —
  that's the entire premise of needing a fix in the first place. Training
  the model to expect one in the prompt teaches a shortcut that won't
  exist at the point this project claims to be useful.
- **Memorization risk.** A CVE ID is a near-unique identifier per training
  example — almost the definition of a key a model can memorize an output
  against instead of learning the general skill of reading vulnerable code
  and fixing it. That's a direct threat to the Day 4 quality claim: an
  inflated exact-match number driven by ID memorization would look
  identical to a genuine capability improvement without careful eval
  design, and this project doesn't have a mechanism today to tell the two
  apart.
- **Why CWE stays, not just gets dropped too:** unlike a CVE ID, a CWE
  (e.g. CWE-79, "Cross-site Scripting") is a coarse category shared by
  hundreds of examples across the dataset — it can't function as a
  memorization key the way a near-unique CVE ID can. It's also a
  realistic signal: a real deployment of this kind of tool would plausibly
  pair with a SAST/vulnerability scanner that flags *what kind* of
  weakness it found, even without knowing it's specifically "CVE-2023-
  0001." Keeping CWE frames the task as "given a flagged weakness
  category, fix it" rather than either the unrealistic "given the exact
  CVE" or the much vaguer, likely harder-to-learn "find and fix anything
  wrong with this code, no hints."

**How Day 3's eval should show this isn't just memorization:** this ADR
is a design decision, not proof the risk is fully closed — closing it is
eval work, not a data-prep-stage claim. The test split is disjoint at the
CVE-group level (ADR-0004), which already prevents literal train/test
duplication of the same CVE's rows. Day 3/4 should go further and report
performance broken out at minimum by whether the exact CWE category
appeared in training (it will, broadly, since CWEs repeat across many
CVEs) versus a held-out sanity check on a handful of examples whose
specific *repo* never appeared in training — the closest available proxy
here for "does this generalize past a memorized specific case" given the
dataset's structure. Flagged here now so it doesn't get improvised later.

**Alternatives considered:**
- *Keep the CVE ID*: rejected for the memorization/distribution-mismatch
  reasons above.
- *Drop CWE too, describe the task generically ("this code has a
  vulnerability, fix it")*: rejected as a harder, vaguer training signal
  with no realistic offsetting benefit — CWE isn't a memorization risk the
  way CVE ID is, so dropping it buys safety it doesn't need to buy at a
  real cost to how learnable the task is.

**Revisit if:** Day 3/4's eval (see above) finds evidence of CWE-level (not
just CVE-level) memorization, or finds the CWE-conditioning framing itself
doesn't match how the eventual benchmark prompts are posed.

## ADR-0006 — LoRA rank 32 (alpha 64), chosen by sweep; train for 2 epochs, not 3

**Date:** 2026-09-07 (Day 2 close, first full local run)

**Decision:** Ship `r=32`, `alpha=64` (`configs/default.yaml`, `LoRAConfig`).
Selected by a three-candidate sweep over `r ∈ {8, 16, 32}` with `alpha = 2r`,
dropout and `target_modules` held fixed so rank is the only variable. Every
figure below comes from `lora_bench_training_artifacts.zip`
(`lora_sweep_results.json` and `run_metadata.json`) produced by the run at
`git_sha 40a4d33`; none is estimated.

**Sweep (50-step probes, completion-only validation loss):**

| rank | alpha | val_loss | peak VRAM |
|---|---|---|---|
| 8 | 16 | 0.9955 | 3.81 GiB |
| 16 | 32 | 0.9747 | 4.69 GiB |
| **32** | **64** | **0.9576** | 5.61 GiB |

**Full run at r=32** (2,397 train / 300 val examples, 3 epochs, 450 steps,
effective batch 16): eval loss 0.9184 → 0.8892 → 0.8783 → **0.8702 (step
296)** → 0.8781 → 0.8776 → 0.8775. Train loss 1.3158 → 0.8167.

**Why r=32:** lowest validation loss of the three probed, and the ordering is
monotone in rank rather than noisy, which is the pattern you would expect if
rank is the operative variable. Peak VRAM rises monotonically too (3.81 →
4.69 → 5.61 GiB) and even the largest fits the 7.93 GiB card with headroom,
so the extra capacity costs nothing that mattered here.

**What this does NOT establish:**
- **r=32 is the best of three probed, not an optimum.** Loss was still
  falling at the top of the swept range. A defensible next step is probing
  r=64 rather than treating 32 as converged.
- **These are 50-step probes**, not converged losses per rank. They rank the
  candidates; they are not each rank's final quality.
- **The probes' `elapsed_seconds` must not be read as a per-rank cost.**
  Recorded: 1002 s (r=8), 674 s (r=16), 461 s (r=32) — *decreasing* with
  rank, which is backwards. That is first-candidate warm-up (allocator
  growth, cuDNN autotune, cold caches), not a property of rank. Use
  `peak_vram_bytes` for the cost axis; it is monotone and means what it says.

**Amendment to the epoch count:** validation loss bottomed at **step 296
(epoch 2.0)** and rose slightly for the rest of epoch 3. The shipped adapter
is nonetheless correct — `load_best_model_at_end=True` with
`metric_for_best_model="eval_loss"` restored checkpoint-296 before saving —
but the third epoch bought nothing and cost roughly a third of a five-hour
run. **Future runs should use `FULL_EPOCHS = 2`.** The default is left at 3
in the notebook only because changing it would invalidate the comparison the
numbers above come from; change it with the next full run.

**Comparability caveat — this one is load-bearing.** These eval losses were
measured at `per_device_eval_batch_size=1`. Earlier Colab T4 figures used
Hugging Face's default of 8. Hugging Face averages per-eval-batch losses
unweighted, so with variable-length sequences the two are on different
scales: an identical model scored 1.2179 at batch 8 and 1.3289 at batch 1 on
the same two-step probe, with byte-identical train loss. **Never table these
against the Colab numbers.** Any future comparison must fix eval batch size
and say what it was.

**Hardware note:** this run was local (RTX 5050 Laptop, 8 GiB, Windows,
sm_120), not the free Colab T4 the notebook header still describes. The
eval-batch default of 8 was the direct cause of repeated OOMs on the smaller
card — full logits are materialized per batch (`batch × seq × 151,936 vocab`,
upcast to fp32 ≈ 4.6 GiB at batch 8) before the cross-entropy reduction.
Capping eval batch to the training batch cut peak VRAM from 8.64 GiB
(spilling into system RAM via WDDM) to 3.36 GiB. See ADR-0007 for which
hardware the benchmark's cost column prices.

**Revisit if:** a probe at r=64 continues the downward trend (the swept range
was too narrow); or a sweep over `target_modules`/dropout — neither of which
was varied here — moves validation loss more than rank did.

## ADR-0007 — Benchmark methodology: an all-CPU run, and why

**Date:** 2026-09-11 (Day 3 close)

This ADR documents how the base/fine-tuned/quantized comparison was actually
run, not how the project brief originally assumed it would run. Two hardware
facts changed the shape of the benchmark from what ADR-0006 anticipated, and
both are recorded here rather than smoothed over.

### The GPU is not usable on this machine

`Get-PnpDevice` shows the RTX 5050 Laptop GPU with status **"Unknown"**,
absent entirely from `Win32_VideoController`'s active display-driver list.
No Device Manager error code, not disabled via `ConfigFlags` -- just not
bound to a functioning driver. This is below WSL2, CUDA, and llama.cpp:
`nvidia-smi` inside WSL2 fails with `Failed to initialize NVML`, and
`dmesg` shows the paravirtualized GPU kernel driver (`dxgkrnl`) itself
failing ioctls (`dxgkio_query_adapter_info: Ioctl failed: -22`) plus a
kernel WARNING in the GPU sync path. A `wsl --shutdown` and restart did not
clear it. This is a driver-level regression on this specific machine, not a
llama.cpp, WSL2, or CUDA-toolkit configuration problem -- ADR-0006 confirms
the same GPU trained the adapter (RTX 5050 Laptop, 8 GiB), so this broke
sometime between that run and Day 3, not before it.

Fixing it needs a driver reinstall and likely a reboot -- outside what this
session did unattended. Every variant in this benchmark ran on CPU as a
result, not by choice.

### Windows 11 Home's Smart App Control blocks llama.cpp outright

Separately (see ADR-0006's amendment): Smart App Control's code-integrity
policy blocks llama.cpp's unsigned prebuilt binaries natively on Windows
(CodeIntegrity Event 3077, identical failure on the CUDA and CPU release
builds). All llama.cpp work -- conversion, quantization, and now serving --
runs in WSL2 instead.

### The consequence: this is an all-CPU benchmark, priced as one

The original plan (base/fine-tuned on GPU via transformers, quantized via
llama.cpp with GPU offload) is not available on this machine. Rather than
reporting quality/size only and leaving latency/cost as n/a, every variant
generated on CPU, and every variant's latency/throughput/cost is a real,
measured CPU number -- not a caveated substitute for a GPU number that
doesn't exist:

- **base, finetuned:** transformers + bitsandbytes NF4, device_map="cpu".
  Measured throughput: ~1.28 tok/s (16 threads).
- **quantized:** Q4_K_M via llama-server (llama.cpp b10883), CPU backend,
  in WSL2. Measured throughput: ~30 tok/s generation, ~111 tok/s prompt
  processing.

This is a coherent, single-hardware-class benchmark (one CPU, three
variants), not three variants each priced against whatever hardware
happened to work. It answers a different question than the GPU-vs-GPU
comparison originally planned: not "how fast is the quantized model
relative to the others on the hardware you'd actually deploy on," but "how
do these three variants compare when nothing on this machine can use its
GPU." Both are legitimate; this ADR is explicit about which one this
benchmark actually measures.

### The split: test.jsonl, never val

val.jsonl selected the checkpoint (load_best_model_at_end,
metric_for_best_model="eval_loss"); scoring the fine-tuned variant on the
split that picked its own checkpoint would hand it an advantage the base and
quantized variants never get a chance at. test.jsonl is the only split
untouched by both training and model selection. EvalConfig.split already
defaults to "test" for this reason (see its docstring).

### Subset size and decoding: a documented deviation, not a silent shortcut

EvalConfig defaults to subset_size=50, max_new_tokens=300. This run used
subset_size=12, max_new_tokens=128, recorded in benchmark_manifest.json,
not assumed from the config. Why: at ~1.28 tok/s, the full default is
50 x 300 / 1.28 ~= 3.25 hours -- per torch variant, ~6.5 hours for
base+finetuned combined, before the quantized variant even starts. That is
not a reasonable single-session budget. subset_size=12 and
max_new_tokens=128 bring base+finetuned to roughly 20 minutes each, ~40
minutes combined, plus a few minutes for the quantized variant.

This is the same "deterministic first-N, a decision recorded in the
manifest" principle EvalConfig's own comments already describe for
subset_size -- applied under a real constraint this run actually hit, not a
hypothetical one. Decoding was greedy throughout, recorded per record
(greedy: true, max_new_tokens: 128), never assumed.

### Quality: exact match after extract_code, with counts and CIs

Qwen2.5-Coder-Instruct wraps output in markdown fences by construction;
scoring raw text would make exact match zero for every variant regardless
of quality, which is eval.py's whole reason for applying extract_code
before comparison. Real run, n=12, `subset_size=12`/`max_new_tokens=128`
(see above):

| variant | n | exact match | mean similarity | mean latency (s) | ms/output tok | capped | cost/1k tok |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 12 | 0/12 (0.0%) | 0.137 (CI 0.079–0.208) | 120.13 | 938.5 | **100%** | $0.177 |
| finetuned | 12 | 0/12 (0.0%) | 0.376 (CI 0.227–0.527) | 77.83 | 996.7 | 33% | $0.188 |
| quantized | 12 | 0/12 (0.0%) | 0.379 (CI 0.239–0.519) | 4.48 | 57.4 | 33% | $0.011 |

**Exact match is zero across the board** -- expected at `max_new_tokens=128`
on a code-fix task with real fixes often longer than that, and exact match
is a strict, all-or-nothing metric on top of an already-short generation
budget. It is not evidence the fine-tune failed; **mean similarity is where
the fine-tune's effect actually shows**: base 0.137 vs. finetuned 0.376 --
nearly a 3x improvement, a real, substantial quality gain from fine-tuning
on this sample.

**The base model never stops on its own (`capped_rate=100%`); the
fine-tuned and quantized models do most of the time (`33%`).** This is a
second, independent signal that fine-tuning changed real behavior, not just
a similarity-score artifact: the base model was never taught this task's
turn-taking convention and just keeps generating until cut off, inflating
its latency and cost columns for reasons that have nothing to do with
per-token speed.

**Paired comparison** (`compare_variants`, by sequence similarity):

- **base → finetuned:** 10 improved, 2 regressed, 0 unchanged (of 12). The
  fine-tune helps on the large majority of these examples.
- **finetuned → quantized:** 6 improved, 5 regressed, 1 unchanged (of 12) --
  roughly a wash on this metric and this sample size. This does not
  contradict the merge-fidelity check's +0.1239 eval_loss regression;
  sequence similarity and eval_loss are different metrics, and n=12 is too
  small to resolve a difference this size either way. Read as: quantization
  does not show an obvious quality cliff on mean similarity at this sample
  size, while the more sensitive eval_loss check shows real drift. Both are
  true at once.

**Quantized is far cheaper and faster, consistent with its own throughput
measurement**, not a separate finding: ~17.4 tok/s vs. ~1.0 tok/s effective
throughput (output tokens per wall-clock second, including the capped-rate
effect) translates directly into the 4.48s vs. 77.83s mean latency and the
$0.011 vs. $0.188 cost/1k tokens. None of this is a quality claim -- it is
what "same 16-core CPU, llama.cpp's C++ inference vs. Python-level 4-bit
dequant" actually costs.

### Memory: two instruments, and a caveat the harness's own guard can't catch

Both instrument families in MEMORY_METRICS that assume a GPU
(torch_max_memory_allocated, torch_max_memory_reserved) are meaningless
here -- there is no CUDA context to measure. The only applicable instrument
for a CPU-only run is process_rss:

- **base, finetuned:** psutil.Process().memory_info().rss of the Windows
  Python process running the notebook.
- **quantized:** not recorded (peak_memory_bytes=None). llama-server runs
  in a separate WSL2 VM; its RSS is a different OS's process, not this
  Windows process's. Labeling it process_rss too would pass eval.py's strict
  same-instrument check (it only compares the name, not which process or OS
  produced the reading) while implying a precision the cross-VM reading
  doesn't have. Recording it as unmeasured is more honest than a label
  match that overstates comparability the harness's guard isn't designed to
  catch.

### Cost: a CPU instance-hour, substituted explicitly for the GPU default

eval.DEFAULT_GPU_HOURLY_USD (0.526, AWS g4dn.xlarge, one T4) prices a
GPU-hour. Nothing in this benchmark ran on a GPU, so pricing against it
would be a unit mismatch dressed up as a number. This run instead prices
against AWS c5.4xlarge, $0.68/hour on-demand, us-east-1 (checked September
2026) -- 16 vCPU, matching this machine's 16 logical cores. Under one flat
rate applied to all three variants (all on the same CPU, this round), cost
is a monotone transform of throughput; the number exists for external
comparability, not because it says something latency doesn't already say.

### Q4_K_M is a mixed scheme, not uniformly 4-bit

Measured from the quantizer's own log (ADR-0006): 5.08 bits per weight, not
4. token_embd and roughly half of each block's ffn_down/attn_v are
quantized to q6_K; the rest to q4_K.

### Full provenance

Recorded in `data/benchmark/benchmark_manifest.json` (gitignored like the
rest of `data/`, per this project's standing convention for generated,
reproducible artifacts) via `BenchmarkManifest`
(`src/lora_bench/eval.py`), not repeated from memory here: git SHA, resolved
`transformers` (4.57.6), `peft` (0.20.0), `bitsandbytes` (0.50.2), and
`torch` (2.11.0+cu128) versions, `lora_bench.__version__`, the adapter path,
both llama.cpp versions either side of the GGUF pipeline, and the data-prep
manifest contents. `gpu_name`/`gpu_driver_version` are `None` -- accurately,
given the section above.

### The merge-fidelity result, and what it means for every quality number above

scripts/verify_merge.py (ADR-0006's amendment) found real drift: the merged
model scores 0.1239 worse (eval_loss) than the base(NF4)+adapter form it was
merged from, measured together in one process. This is not disqualifying,
but it means the quantized row's quality number is not a clean read of "how
good is the fine-tuned model." It is a read of that, plus an unexplained
~0.12 loss regression from the merge step, compounded with whatever the
Q4_K_M quantization itself costs. The quantized row stays in the table
below -- dropping it would hide a real, measured result -- but it carries
this caveat explicitly rather than by implication, and the merge's
contribution to any quality gap is not yet separated from the
quantization's.

### What would change this ADR

A working GPU on this machine (driver reinstall) would let a second run
report GPU numbers for direct comparison against this all-CPU one. Isolating
the merge's ~0.12 loss regression from Q4_K_M's own quantization cost would
need evaluating the unquantized merged model and the quantized GGUF against
the same val split separately -- not done here, since this ADR's job was the
benchmark, not a second fidelity investigation.

### ADR-0006 amendment — producing the GGUF artifact (2026-09-10)

**Toolchain provenance** (ADR-0007's manifest will carry this too):

- llama.cpp checkout `434ddbbc0e30522e897670681e503b797c12b7c1`,
  cloned to `C:\Users\harsh\llama.cpp`.
- `convert_hf_to_gguf.py` from that checkout, `--outtype f16`.
- Merge produced by `scripts/merge_adapter.py` on **CPU** at fp16.
- F16 GGUF: **3.09 GB**.

**Correction to a claim this ADR should not repeat.** An earlier draft of the
Day 3 reasoning said `llama-cpp-python` "ships prebuilt wheels and has no
runtime beyond itself." Both halves are wrong for this project:

- PyPI's default index for 0.3.35 (2026-08-17) carries only a source
  distribution, and the `cu128` extra index did not resolve a wheel for this
  Python/platform combination. Building the sdist needs CMake + MSVC, which
  this machine does not have.
- The tooling that *produces* the artifact — `convert_hf_to_gguf.py` and
  `llama-quantize` — lives in the llama.cpp repository, not in the Python
  package. "No runtime beyond itself" is true for serving and false for
  producing.

**Cross-version tokenizer footgun (found the hard way).** The merge and the
GGUF conversion run under different major versions of `transformers` **by
construction**: llama.cpp's `requirements-convert_hf_to_gguf.txt` pins
`transformers==4.57.6`, while training ran on 5.16.1. transformers 5 saves
special tokens under `extra_special_tokens` as a **list**; 4.x expects that
key to be a **dict** and fails with
`AttributeError: 'list' object has no attribute 'keys'`.

The base model's original `tokenizer_config.json` uses
`additional_special_tokens`, which is list-typed and understood by both.
`scripts/merge_adapter.py` now performs that rename automatically after
saving the tokenizer (`normalize_tokenizer_config`, five unit tests). The
change is metadata-only: no weights, vocab or merges are touched. Recorded
here because the first conversion needed the edit by hand, and a future
re-run should not have to rediscover it.

**Side effect worth flagging:** installing llama.cpp's converter requirements
into the shared venv downgraded `transformers` 5.16.1 → 4.57.6 (and `numpy`
2.4.6 → 2.2.6, plus `tokenizers` and `huggingface-hub`). The test suite still
passes, but **the environment that produced this ADR's numbers no longer
exists in that venv.** Any re-measurement must state its `transformers`
version, for the same reason this ADR already warns about eval batch size:
two numbers produced under different loss-computation code are not
comparable just because they are both called "eval loss."

**Merge-fidelity check: PENDING.** The verification this ADR calls for —
confirming the NF4-trained adapter survives merging into a true fp16 base —
has **not** been run. The GGUF was produced without it. Until it is, this
ADR does not claim the quantized artifact is the model that was fine-tuned;
it claims only that a merge was performed. See ADR-0007 for how the check
must now be run (both models measured under one `transformers` version,
rather than against this ADR's historical 0.8702).

### ADR-0006 amendment — Q4_K_M artifact produced (2026-09-12)

**Measured, from the quantizer's own output — not estimated:**

| | |
|---|---|
| F16 GGUF | 2944.68 MiB (16.00 BPW), 3,093,668,864 bytes on disk |
| Q4_K_M GGUF | 934.69 MiB (5.08 BPW), 986,048,000 bytes on disk |
| Compression | **3.14x** smaller |
| Quantize time | 150.1 s, 16 threads |
| Tensors | 338/338 (141 f32 passed through, 197 f16 quantized) |

Q4_K_M is a mixed scheme, visible in the log and worth stating because "4-bit"
alone is misleading: `token_embd` and roughly half of each block's
`ffn_down`/`attn_v` went to **q6_K**, the rest to **q4_K**. The effective rate
is 5.08 bits per weight, not 4.

**Toolchain provenance (for ADR-0007's manifest):**

- Converter: llama.cpp `434ddbbc0e30522e897670681e503b797c12b7c1`,
  `convert_hf_to_gguf.py --outtype f16`
- Quantizer: llama.cpp release **b10883**, commit `91f6a6cf3`, version
  0.4.0-dev, prebuilt `ubuntu-x64`, CPU backend `libggml-cpu-alderlake.so`
- **Two different llama.cpp versions sit either side of this pipeline.** That
  is an artifact of how it was produced, not a decision; record both rather
  than implying one.

**Where it ran, and why that is not incidental.** Quantization was performed
in **WSL2 (Ubuntu)**, not native Windows. Windows 11 Home has **Smart App
Control enforced** (`VerifiedAndReputablePolicyState = 1`), which blocks
llama.cpp's unsigned binaries: eight CodeIntegrity Event 3077 entries record
`llama-quantize.exe` failing to load `llama.dll` against the code-integrity
policy, identically for the CUDA and CPU builds. SAC can only be disabled
permanently (re-enabling requires reinstalling Windows), so WSL2 was taken
instead. Ubuntu's WSL image also ships without `libgomp1`, which llama.cpp
links for OpenMP; installing it was the only other prerequisite.

Anyone reproducing this on Windows 11 Home will hit the same wall. It belongs
in the README's setup notes, not only here.

**Merge-fidelity check: STILL PENDING.** The Q4_K_M artifact now exists, and
it was produced from a merged model whose fidelity has not been verified. This
ADR continues to claim only that a merge was performed. Until the check runs,
no quality number derived from this artifact can be attributed to the
fine-tuned model rather than to the merge.

### ADR-0006 amendment — merge-fidelity check: real drift, not noise (2026-09-11)

`scripts/verify_merge.py` measured base(NF4)+adapter and the merged model
against each other, in one process, under one `transformers` version
(4.57.6) -- never against this ADR's historical 0.8702, which was measured
under 5.16.1 and is not comparable for the same reason eval batch size
isn't. 50-example deterministic subset of `val.jsonl`, batch size 1, both
models at float32 compute (no CUDA in this venv; fp16 CPU matmul has no
fast vectorized path and is 10x+ slower -- see the script's own docstring):

| | eval_loss | elapsed |
|---|---:|---:|
| base(NF4) + adapter | 0.970989 | 1796.1s |
| merged (fp16 weights, fp32 compute) | 1.094882 | 291.5s |
| **delta** | **+0.1239** | |

This is not "a few thousandths" -- it is real, measurable drift: the merged
model scores materially *worse* than the NF4+adapter form it was merged
from. The mechanism the merge script's own docstring warned about is
confirmed, not just theoretical: the adapter was trained against
NF4-*dequantized* weights, and merging into a true fp16 base is different
arithmetic that this project's own numbers now show changes behavior.

**Consequence for anything downstream of this merge** (the GGUF conversion,
the Q4_K_M quantization, any benchmark row scored against either artifact):
those numbers are not a clean read of "the fine-tuned model's quality." They
are a read of "the fine-tuned model's quality, plus an unexplained ~0.12
loss regression from merging." ADR-0007's benchmark methodology must state
this plainly rather than let a quantized-row number imply a fidelity this
ADR cannot support. A quality number from that pipeline is not disqualified
from being reported -- but it is a documented caveat, not a clean
attribution to fine-tuning.

**What this does not tell us:** whether the drift is a bug (a merge step
computing something wrong) or an inherent property of NF4-dequantized
training producing a model that doesn't survive re-quantization at a
different precision. Distinguishing those is future work, not blocking --
but reporting the number without that caveat would be.

### ADR-0006 amendment — the Q4_K_M "corruption" was a `/mnt/c` I/O artifact, not the file (2026-09-11)

While preparing to benchmark the quantized variant, `llama-cli` reported:
`tensor 'blk.26.ffn_up.weight' data is not within the file bounds, model is
corrupted or incomplete` -- loading the artifact directly from
`/mnt/c/Users/harsh/lora_bench_runs/`. That looked like real corruption in
the artifact this ADR already recorded sizes for, so it was treated as one
(and reported as such before being fully isolated -- worth naming plainly
rather than quietly correcting).

It wasn't. Isolation, in order:

1. SHA-256 was identical across the original file and every copy made
   during debugging -- never evidence of corruption on its own, but
   consistent with "the bytes on disk are fine."
2. The independent `gguf` Python library (a different codebase than
   llama.cpp's C++ loader) read the same file and reported `blk.26.ffn_up.weight`
   fully in-bounds, contiguous with its neighbors, with the last tensor
   ending exactly at EOF. A second implementation agreeing the layout is
   sound is real evidence, not just consistent with one.
3. A byte-for-byte-identical re-quantize (Q4_K_M quantization is
   deterministic; the fresh output's SHA-256 matched the original exactly)
   loaded and generated correctly via `llama-server` -- but only once copied
   to WSL's native filesystem first. Loading the *same bytes* from `/mnt/c`
   directly (via `llama-server` this time, to rule out an unrelated
   `llama-cli` conversation-mode hang that muddied earlier attempts) stalled
   for 20+ seconds accumulating only ~6 seconds of CPU time, blocked on a
   futex -- the signature of a large mmap stalling on `/mnt/c`'s 9P bridge,
   not a computation.

**Conclusion:** the artifact was never corrupted. `/mnt/c` access to a
~1 GB file over WSL2's cross-filesystem bridge is unreliable enough to
produce a spurious bounds error on an otherwise-valid file. Standing
practice from here: copy any GGUF this project will actually run against
into WSL's native filesystem (`~/lora_bench_runs/`) first;
`/mnt/c/Users/...` is fine for one-shot writes (that is how
`llama-quantize`'s own output already reached disk) but not for repeated or
performance-sensitive reads.

### ADR-0006 amendment — the GPU came back; merge-fidelity re-confirmed on the full val split (2026-09-12)

The RTX 5050's "Unknown"/absent-from-`Win32_VideoController` state that
ADR-0007 documents turned out to be `CM_PROB_PHANTOM` (Device Manager Code
45: "not connected to the computer"), not a corrupted driver -- the driver
package itself (NVIDIA, `32.0.16.1664`, dated `8/23/2026`) was entirely
normal. The Windows System event log showed Modern Standby with frequent
lid-close cycles, including a 33-hour Modern-Standby sleep just before the
GPU was found broken -- a well-known failure mode where a hybrid-graphics
laptop's dGPU fails to re-enumerate on the PCIe bus after S0ix sleep. **A
full cold reboot fixed it** -- `nvidia-smi` and `torch.cuda.is_available()`
both confirm the GPU (`NVIDIA GeForce RTX 5050 Laptop GPU`, sm_120,
bf16-capable) is usable again, on Windows and inside WSL2. No driver
reinstall was needed or attempted.

`scripts/verify_merge.py` now auto-detects CUDA and uses it (bf16 compute,
matching the training notebook's own dtype choice) rather than always
forcing CPU/fp32. Re-run on the **full 300-example val split** (the earlier
CPU run used a 50-example subset for tractability):

| | eval_loss | elapsed |
|---|---:|---:|
| base(NF4) + adapter | 0.870088 | 33.7s |
| merged (bf16 compute) | 0.971361 | 22.5s |
| **delta** | **+0.1013** | |

This **confirms** the earlier CPU/fp32/50-example finding rather than
changing it: real, material drift (not "a few thousandths"), now measured
more rigorously (the full val split, at the GPU's native bf16 precision
instead of a CPU-forced fp32 substitution). The magnitude moved slightly
(+0.1013 vs. the earlier +0.1239) -- expected, given both the larger sample
and the different compute precision -- but the conclusion is the same: the
merge changes the model's behavior, and every quality number downstream of
it (GGUF conversion, Q4_K_M quantization, the benchmark's quantized row)
still carries this as a real, documented caveat, not a hypothetical one.

Note `base(NF4)+adapter`'s 0.870088 sits close to ADR-0006's original
0.8702 (measured under `transformers` 5.16.1, batch 1, GPU) -- closer than
the CPU run's 0.970989 was. That is not evidence the two are now
comparable; it means this run's conditions (GPU, native precision, batch 1)
happen to resemble the original run's conditions more closely than the
CPU/fp32 substitution did. The rule stands: never table this against
0.8702 directly, since the `transformers` version still differs (4.57.6
vs. 5.16.1) and this script's whole purpose is to avoid that exact
comparison by measuring both current forms of the model against each other
instead.
