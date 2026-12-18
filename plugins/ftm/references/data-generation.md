# Data generation reference

Used by `/ftm:start` step 4 and `/ftm:improve` step 4, and by the `ftm:data-generator` agent.
A 1.7B model learns the distribution it is shown: diversity and correctness of the training rows
matter more than volume.

## Contents
- Budget and priorities
- Diversity axes
- Batch protocol
- Format rules (records schema)
- Anti-leakage rules
- Reviewing a batch

## Budget and priorities

- Target ≈ 300 training rows (`RECOMMENDED_TRAIN_ROWS`) + 40 golden; minimum 50 training rows.
- Priority: **real > feedback (user corrections) > synthetic**. Real rows define the
  distribution; synthetic rows widen it and fill gaps; never let synthetic rows outnumber real
  ones 20:1 if real rows exist - generate fewer, more varied rows instead.
- Per improvement round: 40-120 targeted rows is usually enough. Flooding one failure category
  causes regressions elsewhere (the champion comparison will catch it).

## Diversity axes

Pick 4-8 axes that matter for this task; give each batch a different combination of values.

| Axis | Example values |
|---|---|
| Input length | very short (1-2 lines), typical, long (near the tier's `seq_len`) |
| Topic / domain | the 3-6 subject areas the user mentioned |
| Difficulty | trivial, typical, hard, adversarial |
| Input quality | clean, typos and shorthand, mixed languages, pasted formatting junk |
| Structure | prose, bullet list, table-like, email thread, transcript |
| Edge cases | empty or irrelevant input, contradictions, missing fields, duplicates |
| Output size | zero items, one item, many items |
| Speaker / persona | formal, casual, terse, verbose |

Edge cases deserve 10-20% of rows: the expected behaviour on them (e.g. `{"items": []}`, a
polite "not enough information") must follow from the spec. If the spec does not say what to
do, ask the user before generating.

## Batch protocol

The orchestrating skill:
1. Splits the total into batches of 20-40 rows; one `ftm:data-generator` agent per batch, all
   spawned in one message.
2. Gives each agent a brief like this (one block, nothing else):

   ```
   spec: <home>/projects/<name>/spec.yaml
   output: <home>/projects/<name>/inbox/r<NNN>/syn-r<NNN>-b<K>.jsonl
   round: <N>   batch: <K>   count: 30
   axes: long inputs; typos and shorthand; 0-1 action items
   target: owner given only as initials; due dates written as weekdays   (improve rounds only)
   examples:
   <up to 3 short rows, quoted; omit if none>
   ```
3. Uses a fresh `inbox/r<NNN>/` folder per round so `ftm data add <folder>` imports only the new
   batches.
4. Reviews (below), then runs `ftm data add <folder> --source synthetic --round <N>`.

Targets come from `feedback.md`'s failing-check clusters and lowest rubric axes, written as
*categories of input* ("notes where owners appear only as initials"), never as copied golden
inputs.

## Format rules (records schema)

One JSON object per line:

```json
{"id": "syn-r001-b02-0007", "messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}], "source": "synthetic", "meta": {"origin": "data-generator", "round": 1, "tags": ["long-input"]}}
```

- Last message is the `assistant` target. No `system` message (the engine injects the spec's
  system prompt at build time). Multi-turn only for conversational tasks.
- The assistant content is exactly what the model should output: for JSON tasks, bare JSON
  (no code fence, no prose), valid against `json_schema`; for text tasks, the final text only.
- Never include `<think>` blocks (the engine strips them anyway, and the model runs in
  non-thinking mode).
- `ftm data add` also accepts `{"prompt","completion"}` / `{"input","output"}` JSONL and CSV with
  `input,output` columns; use these for converted real data.
- Duplicates (same normalised user content) are dropped on import and reported.

## Anti-leakage rules

- The golden set (`data/golden.jsonl`) is the exam. Nobody who writes training data may read it:
  not the data-generator, not the orchestrating skill when writing briefs.
- After the golden freeze, take brief examples only from a previous round's
  `rounds/r<NNN>/train.jsonl` (already golden-filtered) or from the user's messages, never from
  `data/real/` files (they still contain the golden rows) or eval outputs.
- `feedback.md` describes failures as paraphrased clusters; pass those descriptions on, never
  quote eval inputs.
- At build time the engine drops any training row whose user text is a near-copy of a golden
  input (`near_golden` in `data_manifest.json`): word-n-gram Jaccard ≥ 0.6, ignoring case and
  punctuation, with shorter n-grams for short golden inputs, and the same words in any order
  count as a copy. Many `near_golden` drops mean the
  generator is drifting toward the exam: tell it to vary content more.

## Reviewing a batch

Before importing, Read ~3 random rows per file and reject the batch if any of these hold:
- invalid JSON lines, a missing `assistant` turn, or outputs that would fail a spec check;
- rows that are near-copies of each other or of the brief's examples;
- outputs that contradict the spec (wrong fields, invented facts, wrong tone);
- every row ignores the requested axes.

After import, `ftm data stats` shows counts per source; after `ftm data build`,
`data_manifest.json` lists dropped rows with reasons (`duplicate`, `golden_duplicate`,
`near_golden`, `rejected_round`, or a target problem such as an output failing the spec's format).
`rejected_round` means the synthetic rows were added for a round that was rejected: they were that
round's change and stay out of later rounds. Generate data of a different kind instead of
regenerating the same batch.
