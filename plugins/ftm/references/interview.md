# Interview reference

Used by `/ftm:start` step 3. The goal is a spec that a program and a judge can score without
asking the user again. One question per turn; recommended option first; never ask what you
already know.

## Contents
- Question bank (by dependency order)
- Turning answers into the spec
- spec.yaml template
- Acceptance criteria: good vs bad
- Checks cookbook
- Rubric anchors
- When the task is a bad fit

## Question bank

Pick the questions whose answers you do not have yet. Offer concrete options built from what you
know so far; the user can always type "Other".

### 1. Task
- "What should the model do, in one sentence?" Options: 2-3 guesses from context, e.g. "Turn
  meeting notes into action items (Recommended)", "Summarise support tickets".
- "Who or what calls it?" (you in a chat, a script, another app) - decides strictness of format.
- "What is one input it will see, and the output you would want?" - ask the user to paste one.

### 2. Input / output format
- "What should the output look like?" Options: "JSON with fixed fields (Recommended for
  programs)", "Short plain text", "Markdown", "One label from a fixed list".
- If JSON: "Which fields, and which are required?" - propose a schema from the example.
- "How long are typical inputs?" Options: "A few lines", "About a page", "Several pages".
  Inputs over ~3,000 words do not fit a 4 GB GPU's training window; warn early.
- "How long should outputs be?" - becomes `max_chars` and `generation.max_tokens`.

### 3. Success criteria
- "What makes an output wrong or unusable?" (invented facts, missing items, wrong format, wrong
  language...) - each answer becomes a check or a rubric axis.
- "What would a perfect answer have that an okay one lacks?" - becomes the "5" anchor.
- "How often may it be wrong and still be useful?" Options: "1 in 20 (Recommended)", "1 in 10",
  "Almost never" - becomes thresholds.

### 4. Examples and data sources
- "Do you have real examples (inputs with good outputs)?" Options: "Yes, files I can point to",
  "Inputs only, no outputs", "No, generate them".
- If inputs only: Claude writes the outputs; the user reviews a sample. Record this in the plan.
- "Where are they?" (paths, export formats) - never ask for secrets; skip `.env`/key files.

### 5. Style preferences
- "Tone?" Options: "Neutral and concise (Recommended)", "Friendly", "Formal".
- "Anything it must always or never do?" (always cite the line, never use first names...).
- "Language?" - only if inputs suggest more than one.

### 6. Constraints
- "Anything that must never appear in outputs?" (personal data, internal names) - becomes
  `not_regex` checks.
- "How fast must it answer?" Options: "Interactive, a few seconds (Recommended)", "Batch, speed
  does not matter" - becomes `targets.min_tokens_per_sec` (default 15).
- "Known tricky cases?" (empty input, multiple languages, contradictions) - feeds data axes.

## Turning answers into the spec

- `name`: short, lowercase, dashes (e.g. `notes2json`); it becomes the Ollama model `ftm-<name>`.
- `system_prompt`: 2-5 sentences: role, the exact output contract, and the 1-2 most important
  rules. The model is small; long prompts cost context and speed.
- `output_format: json` whenever a program reads the output; then add `json_schema` and the
  `json_valid` + `json_schema` checks.
- Every "must" from the user becomes a check if code can verify it, else a rubric axis.
- 3-7 acceptance criteria, each with `verify` (`check` / `judge` / `human`), a `metric`, and a
  `threshold`. Prefer `check` for anything verifiable.
- `generation.max_tokens`: about 1.5x the longest expected output in tokens (1 token ≈ 4 chars).

## spec.yaml template

```yaml
name: notes2json
task: "Turn messy meeting notes into a JSON list of action items."
system_prompt: >-
  You extract action items from meeting notes. Reply with JSON only:
  {"items": [{"task", "owner", "due", "priority"}]}. Use null when a field is not stated.
  Never invent owners or dates.
input_description: "Free-form meeting notes, 3-40 lines, often with typos and shorthand."
output_description: "JSON object {\"items\": [...]} with task, owner, due (YYYY-MM-DD or null), priority (high|medium|low)."
output_format: json
json_schema:
  type: object
  required: [items]
  properties:
    items:
      type: array
      items:
        type: object
        required: [task, owner, due, priority]
        properties:
          task: {type: string}
          owner: {type: [string, "null"]}
          due: {type: [string, "null"]}
          priority: {type: string, enum: [high, medium, low]}
preferences: "Short task phrases starting with a verb. Keep the notes' wording for names."
acceptance_criteria:
  - id: AC-001
    description: "Output is valid JSON matching the schema"
    verify: check
    metric: check:json_schema
    threshold: 0.97
  - id: AC-002
    description: "Owners match the reference owners"
    verify: check
    metric: check:field_match
    threshold: 0.8
  - id: AC-003
    description: "Items are accurate: no invented tasks, owners or dates"
    verify: judge
    metric: rubric:accuracy
    threshold: 0.8
  - id: AC-004
    description: "No action item in the notes is missed"
    verify: judge
    metric: rubric:completeness
    threshold: 0.75
  - id: AC-005
    description: "Overall score (checks + quality) is good enough to rely on"
    verify: judge
    metric: score
    threshold: 0.8
checks:
  - {type: json_valid}
  - {type: json_schema}
  - {type: max_chars, value: 4000}
  - {type: field_match, path: "items[].owner", min_ratio: 0.8}
  - {type: not_regex, pattern: "<think>", name: no_think}
rubric:
  - id: accuracy
    description: "Every item is supported by the notes; nothing invented"
    anchors: {"1": "Several invented or wrong items", "3": "One wrong field or a vague item", "5": "Every item and field is supported by the notes"}
    weight: 2
  - id: completeness
    description: "All action items in the notes are captured"
    anchors: {"1": "Misses most items", "3": "Misses one item", "5": "Captures every item, no duplicates"}
    weight: 2
  - id: style
    description: "Task phrasing follows the user's preferences"
    anchors: {"1": "Long, unclear phrasing", "3": "Mostly short, some rambling", "5": "Short verb-first phrases throughout"}
    weight: 1
generation: {temperature: 0.2, max_tokens: 768, num_ctx: 4096}
targets: {min_tokens_per_sec: 15}
```

`ftm init --template` prints the engine's own template; when they differ, the engine wins.

## Acceptance criteria: good vs bad

| Bad (unmeasurable) | Good (measurable) |
|---|---|
| "Outputs are high quality" | "Judge `accuracy` ≥ 0.8 (normalised) on the golden set" |
| "Always valid JSON" | "`json_schema` check pass rate ≥ 0.97" |
| "Sounds like me" | "Judge `style` ≥ 0.75 using anchors written from the user's 3 sample replies" |
| "Fast" | "≥ 15 tokens/s on this machine (`targets.min_tokens_per_sec`)" |
| "Doesn't leak data" | "`not_regex` for email addresses passes on 100% of items" |
| "Better than before" | (not a criterion: the loop already compares against the champion) |

Each criterion: one property, one metric, one number. 3-7 of them. Thresholds the base model
already meets are fine (they protect against regressions), but at least two should be above the
baseline so the loop has something to win.

## Checks cookbook

| Need | Check |
|---|---|
| Parseable JSON | `{type: json_valid}` |
| Fields and types | `{type: json_schema}` (uses `json_schema`) |
| Length cap | `{type: max_chars, value: N}` |
| Must contain a pattern | `{type: regex, pattern: "...", name: "..."}` |
| Must never contain | `{type: not_regex, pattern: "...", name: "..."}` |
| Field agrees with reference | `{type: field_match, path: "items[].owner", min_ratio: 0.8}` |
| Classification label | `{type: exact_match}` |
| Nullable field never holds a fake null | `{type: not_regex, pattern: '"(owner\|due)": *"(null\|None\|unknown\|n/a)"', flags: i, name: no_null_strings}` |

Name every regex check; the name appears in `feedback.md` clusters.

A schema with `type: [string, "null"]` also accepts the *string* `"null"`. Small base models write it
often (8 of 40 baseline outputs in the notes2json test run), so add the fake-null check for every
nullable string field.

## Rubric anchors

- 2-4 axes; each one property the checks cannot verify (accuracy, completeness, tone, helpfulness).
- Write the 1, 3 and 5 anchors as observable descriptions, not adjectives: "misses one item" beats
  "decent". Judges score 2 and 4 between anchors.
- Weight the axis the user cares most about 2, others 1.
- Put style wishes in `preferences` too; the judge sees both.

## When the task is a bad fit

Say so early, kindly, and suggest an alternative:
- Needs up-to-date world knowledge or long reasoning chains: a 1.7B model will not get there;
  suggest using Claude directly or a retrieval setup.
- Inputs routinely longer than the GPU tier's `seq_len` (doctor shows it): suggest splitting inputs.
- Fewer than ~20 realistic examples and the user cannot judge synthetic ones: results will be
  hard to trust; ask for more examples first.
