# Judging reference

How ftm turns model outputs into trustworthy numbers. Read this when writing a rubric, when a
judge's output is rejected by `ftm judge record`, or when judge scores and user ratings disagree.

## Contents
- Signals and who owns them
- Rubric anchoring
- Blind A/B protocol
- Judge output format (exact)
- Failure modes and fixes

## Signals and who owns them

| Signal | Source | Weight in the score |
|---|---|---|
| Deterministic checks | code (`spec.checks`), every golden item | 50% of `item_score` when the spec has checks |
| Rubric quality | `ftm:judge` agents, every golden item | the other 50% (100% without checks) |
| User rating | the user, ~5 items per round | overrides the judge's quality for that item |
| Pairwise preference | judges (and user ratings ≥ 4 / ≤ 2) | `win_rate`, the main accept signal |

The engine computes everything (`ftm decide`); Claude never edits scores by hand.

## Rubric anchoring

- Each axis has anchors for 1, 3 and 5 that describe **observable** properties of an output
  ("misses one item", "invents an owner"), not adjectives ("good", "poor").
- 2 and 4 are for outputs between two anchors. 5 means no defect the judge can point to.
- Keep axes independent: accuracy (is it true to the input), completeness (is anything missing),
  format/style (does it follow the contract and preferences). Do not create an axis a check
  already measures.
- Weight the axis that matters most to the user 2, others 1. 2-4 axes in total.
- Once the golden set is frozen, the rubric is frozen with it: changing anchors mid-loop makes
  rounds incomparable (start a new project instead).

## Blind A/B protocol

1. `ftm judge packet` writes `judge/packet-K.jsonl` (≤ 10 items each) and `judge/key.json`.
   For every item, a seeded coin decides whether the candidate is `A` or `B`; the champion is the
   other. Round 0 has only `A` (the base model).
2. One `ftm:judge` agent per packet, spawned in parallel, each with only the packet's
   `instruction` text. Judges never see `key.json`, the round number, or which model is new.
3. Judges score A and B independently on every axis, then state a preference (A / B / tie).
4. `ftm judge record --file <result>` validates ids and axes, maps A/B back through the key, and
   merges into `judge/judgments.jsonl` as candidate/champion scores. It refuses to advance until
   every item is judged (`--allow-partial` exists for emergencies; avoid it).
5. `win_rate = (wins + 0.5 · ties) / n`. Accept needs ≥ 0.55 plus the check and speed guards.

Why blind and randomised: LLM judges favour the first position, longer answers, and outputs that
resemble their own style. Randomising position per item cancels the first bias on average; the
judge agent's anti-length and anti-leniency rules target the others.

## Judge output format (exact)

The judge returns a JSON array, one object per packet item:

```json
{"id": "...", "scores_A": {"<rubric id>": 1-5}, "scores_B": {"<rubric id>": 1-5},
 "preference": "A|B|tie", "evidence": "short quote/why for any score < 5"}
```

- Scores are integers 1-5 for every rubric id in the packet.
- Round 0 (no `B` in the items): omit `scores_B` and `preference`.
- `evidence` is required whenever any score is below 5; keep it under 200 characters and
  paraphrase (it ends up in `feedback.md`). The judge writes it blind, in terms of A and B;
  `ftm judge record` prefixes the item's mapping (e.g. `[A=champion, B=candidate] accuracy A:
  ...`), and feedback.md and the spot-check sample show that prefix too. Read "A" through it;
  never assume A is the candidate.
- `ftm judge record` also accepts the array inside a code fence or wrapped as
  `{"judgments": [...]}`, but plain arrays are expected.

## Failure modes and fixes

| Symptom | Likely cause | Fix |
|---|---|---|
| `BAD_JUDGMENTS`: unknown ids or missing axes | judge invented ids or skipped an axis | re-run that one judge; do not hand-edit its output |
| Every score 4-5, win rate ≈ 0.5 | lenient judging, outputs nearly identical | check that `evidence` is filled; if outputs really are identical the round changed nothing |
| Judge loves the candidate, user rates it Bad | judge rewarding fluency or length | user ratings already override per item; mention the disagreement (`judge_user_agreement` in metrics) in the report |
| `NO_CHAMPION_OUTPUTS` | champion's eval outputs were deleted | restore them, or re-run the champion's eval before pairwise judging |
| Judges disagree wildly between packets | rubric anchors too vague | note it for the next project; do not edit the frozen rubric |
