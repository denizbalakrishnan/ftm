# Loop playbook: read feedback.md, pick ONE change

Used by `/ftm:improve` step 2. The engine already proposes a "Suggested next change"; this page
helps you check it and choose well when the evidence points elsewhere.

## Contents
- Reading feedback.md
- Symptom → change table
- Hyperparameter ranges
- Hardware fitting
- After a rejected round
- Extending the exam
- When to stop or rethink

## Reading feedback.md

Read the sections in this order and write down one line each:

1. **Outcome**: accepted or rejected, and by which accept rule (checks, win rate / score, speed,
   veto). A rejection by the speed rule is a hardware/quant problem, not a data problem. The checks
   rule allows drops that sampling noise explains when the eval sampled several answers per item (the
   line then names the sampling-noise standard error), so such a FAIL is a real regression. A line
   ending "- 0.02)" had no noise estimate (one answer per item on both sides, e.g. `--samples 1` or a
   champion from before sampling): at temperature > 0 a 1-2 item drop there may still be seed noise; a difference of an item or two between rounds'
   check rates is not a signal by itself.
2. **Acceptance criteria table**: which criteria are unmet and how far from the threshold.
3. **Failing checks** (clustered): the biggest cluster is usually the cheapest win. Its `shape` line
   says how it fails: more values than the reference means the model invents or over-extracts
   (train on inputs with look-alikes that must be left out), fewer means it misses entries (train on
   inputs with many, buried entries), as many means wrong values. Data aimed at the wrong shape
   does not help: owner-name rows did not fix over-extraction.
4. **Lowest rubric axes** with judge evidence: what kind of mistake, not which item.
5. **User ratings and comments**, and **MCP usage ratings**: the strongest signal. One clear user
   complaint beats a 0.02 metric difference.
6. **Per-source quality**: real vs synthetic. A gap > 0.15 means the synthetic data is
   off-distribution (too clean, too short, wrong style).
7. **Hardware**: peak VRAM %, tokens/s, chosen quant, OOM retries.
8. **Suggested next change**: the engine's rule-based proposal and hypothesis.

Then choose exactly one change. If you deviate from the suggestion, say why in one sentence.

## Symptom → change table

| Symptom (in feedback.md) | One change | Hypothesis template |
|---|---|---|
| A failing-check cluster dominates (e.g. invalid JSON, schema field missing) | data: 40-80 rows targeting that cluster, outputs perfectly formatted | "Targeted rows for <cluster> raise <check> pass rate." |
| One rubric axis lowest, judge evidence shows a consistent mistake | data: rows whose inputs provoke that mistake, with correct outputs | "Rows covering <mistake> raise <axis>." |
| Synthetic quality ≫ real quality (gap > 0.15) | data: regenerate synthetic rows closer to real inputs (length, noise, style), or add real rows | "Real-like synthetic data closes the real/synthetic gap." |
| Corrections from real usage (MCP `rate_output`) available and the model repeats corrected mistakes (spot-check corrections on golden items are never trained on) | data: build again (feedback rows are folded in) plus 20-40 similar rows | "User corrections teach <behaviour>." |
| A 1-epoch run whose loss was still clearly falling at the end (feedback.md "train loss" line, window means) and is above ~0.15, metrics improved last round. After epoch 1 the loss always falls because the run re-sees trained rows; that is not a reason to add an epoch | hyperparameter: `epochs` +1 | "One more epoch improves quality without overfitting." |
| Loss very low, golden quality fell or outputs parrot training phrasing | hyperparameter: `epochs` -1 (or `learning_rate` × 0.5) | "Less training reduces overfitting." |
| Loss noisy or spiking, NaN, or quality unstable between rounds | hyperparameter: `learning_rate` × 0.5 | "A lower learning rate stabilises training." |
| Many rows, varied task, quality plateaued with data changes | hyperparameter: `lora_r` ×2 (and `lora_alpha` ×2) | "More adapter capacity fits the task better." |
| VRAM headroom (feedback.md "VRAM headroom": need vs free) < 70%, no OOM | hardware: `batch_size` ×2 with `grad_accum` ÷2 (same effective batch, faster) | "Larger batches use the GPU fully; same quality, faster rounds." |
| OOM retries or VRAM headroom > 92% | hardware: `batch_size` ÷2 (with `grad_accum` ×2); at batch 1 only after an OOM retry or a need above 100% of the free VRAM, `lora_r` ÷2 (a smaller `seq_len` would cut training rows; at batch 1 and ≤ 100% the run is tight but fits: change nothing) | "Smaller memory footprint avoids OOM retries." |
| Long inputs truncated (outputs miss content from the end of long inputs) | hardware: `seq_len` up if VRAM allows, else data: shorter inputs | "A longer window covers whole inputs." |
| Rejected only by the speed rule | none of the above; the export already tries smaller quants. Tell the user; consider a lower `targets.min_tokens_per_sec` only in a new project | - |

Keep the effective batch (`batch_size × grad_accum`) constant when changing hardware settings so
the change stays a hardware change, not a hyperparameter change.

## Hyperparameter ranges

Defaults (`defaults.py`): `learning_rate` 2e-4, `epochs` 2, LoRA `r`/`alpha` from the VRAM tier
(16/32 on 3-9 GB). Sensible ranges for a 1.7B model with QLoRA:
- `learning_rate`: 5e-5 … 3e-4. Halve rather than double.
- `epochs`: 1 … 5. More than 4 with < 300 rows usually overfits.
- `lora_r`: 8 … 64 (alpha = 2 × r). Above 32 rarely helps tasks this size.
- `warmup_ratio`, `lora_dropout`, `optim`: leave at defaults unless a run diverges.

Pass exactly one override: `ftm plan --hypothesis "..." --change epochs=3`. The engine validates
the key and range.

## Hardware fitting

The engine picks `seq_len`, `batch_size`, `grad_accum` and `lora_r` from usable VRAM, and adjusts
them from the last run's telemetry: it compares the last run's need (peak + CUDA context) with
the VRAM free now; below 70% it may step the batch up; above 92% or after an OOM retry it halves
the batch. When `reasons` say "keeping batch", leave `batch_size` alone: the engine already
judged it. At batch 1 above 92% it keeps the config and its
`reasons` suggest `--change lora_r=<r/2>` or closing programs that use VRAM. On an OOM inside a
run it halves the batch (or, at batch 1, `seq_len`, min 512) and retries up to twice. `seq_len`
never exceeds the longest training row (rounded up to 256). Only override these when
feedback.md shows a problem the automatic fitting did not fix.

## After a rejected round

The champion is unchanged, so the next round is again ONE change against the champion. If the
rejected change was data, its synthetic rows are left out of later builds automatically
(`rejected_round` in `data_manifest.json`), and the engine's suggestion moves to a training change.
Do not regenerate the same kind of rows; if you choose data again, target different input
categories or ask the user for real examples.

## Extending the exam

The core golden set has about 40 items, so one item is 2.5 points of check pass rate and a gate
on it is weak: two rounds a couple of items apart are often within noise, and a model can look
better or worse on a narrow exam for reasons that do not carry over to real use. When decisions
keep landing near the threshold, or the exam misses input kinds the user cares about, add items
instead of re-freezing.

Write the new items blind: from the spec, the user's own examples of new situations, or real
inputs that were never added as data. Never copy or paraphrase training rows or existing exam
items; `ftm data extend-golden` refuses an item whose input matches or nearly copies (word n-gram
Jaccard 0.6 or more) any stored row, including synthetic rows of rejected rounds, usage
corrections and rows of every train.jsonl already built, and lists pairs from 0.4 as warnings
worth rewriting. Each answer must satisfy the spec, as a reference
answer would.

Run `ftm data extend-golden --file items.jsonl --tag ext1 --dry-run` first, fix what it reports,
then run it without `--dry-run` (add `--provenance "who wrote them and how"`). The items go to
`data/golden_ext1.jsonl` with their own lock; golden.jsonl and its lock are never touched, so no
`freeze-golden --force` is needed and the core stays comparable with every earlier round. Later
extensions use ext2, ext3 and so on. Training builds leave out every exam item and near-copies of
them, as for the core. Never delete or move a lock on its own: an extension file without its
lock counts as a tampered exam and stops evals and builds.

The champion was measured on the old exam, so re-evaluate it: `ftm eval --champion` runs its
exported model on the whole exam without changing the round's state, and keeps the old results
in `eval.prev-*`. If the current round was already evaluated on the old exam, decide it first on
that exam; `ftm eval --champion` refuses until then. Decide only compares rounds whose eval
summaries have the same `golden_versions`; on a mismatch it refuses with GOLDEN_MISMATCH and
says which side to bring up to date, then re-judge. Headline numbers cover every item; `by_golden_set` in the eval summary
and metrics.json shows the core and each extension separately, so check that a gain is not
confined to one set.

## When to stop or rethink

- **Plateau**: 3 rejections in a row pause the loop. Do not keep tweaking hyperparameters. Ask the
  user for more real examples or corrections, or revisit whether the task suits a 1.7B model.
- **Repeated failure**: the same job failed 3 times in a row in one round (`paused`, reason
  `repeated failure: <code>`). Ask the user; if the round's own plan is the cause (e.g. an
  override that runs out of memory), `ftm resume` and then re-plan the same round with
  `ftm plan --hypothesis "..." --change k=v` (allowed in `round_planned` / `data_built`; it
  replaces plan.json and keeps the round's data, then `ftm data build`).
- **All acceptance criteria met**: say so; more rounds are optional polish.
- **Metrics good, user unhappy**: the spec does not capture what the user wants. Collect their
  comments; a new project with a sharper spec is the honest fix.
- **Golden too easy** (baseline already passes everything): the exam cannot show progress; this
  also calls for a new project with a harder golden set.
