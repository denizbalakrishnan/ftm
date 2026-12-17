---
name: improve
description: Runs the ftm self-improvement loop on an existing fine-tuning project - reads the last round's feedback, makes exactly one change (targeted data, a hyperparameter, or a hardware setting), retrains, exports, evaluates on the frozen golden set, has judge agents score candidate vs champion, asks the user to spot-check, and keeps the new model only if it wins. Use when the user wants to improve, keep training, continue, resume or iterate on their ftm model, after /ftm:start finished its baseline, or runs /ftm:improve. Not for creating a new project or the first interview (use ftm:start), and not for viewing results or connecting the model to apps (use ftm:status).
argument-hint: "[project name] [number of rounds]"
allowed-tools: Bash(UV_PROJECT_ENVIRONMENT=* uv run --frozen --quiet --project * ftm *) Read
---

# ftm: improve the model, one round at a time

Arguments (may be empty): $ARGUMENTS. The first word may be a project name; a number means
"run that many rounds, then stop".

## How to run the engine

In this skill, `ftm <command>` always means this exact Bash command (one line):

```bash
UV_PROJECT_ENVIRONMENT="${CLAUDE_PLUGIN_DATA}/venv" FTM_HOME="${user_config.home}" OLLAMA_HOST="${user_config.ollama_url}" uv run --frozen --quiet --project "${CLAUDE_PLUGIN_ROOT}/engine" ftm <command>
```

(PowerShell only, if there is no Bash: `$env:UV_PROJECT_ENVIRONMENT="${CLAUDE_PLUGIN_DATA}/venv"; $env:FTM_HOME="${user_config.home}"; $env:OLLAMA_HOST="${user_config.ollama_url}"; uv run --frozen --quiet --project "${CLAUDE_PLUGIN_ROOT}/engine" ftm <command>`.)

- `--project <name>` goes after the subcommand. Each command prints one JSON envelope
  (`status`, `summary`, `data`, `next_actions`, `artifacts`, `error`). Read it before acting.
- Put every path argument in double quotes: the engine returns Windows paths with backslashes,
  and unquoted backslashes are eaten by Bash.
- `ftm next --project <name>` is the source of truth. When in doubt, run it and do what it says.
- Errors: read `error.hint` (and `data.log_tail` for jobs), look the code up in
  `${CLAUDE_PLUGIN_ROOT}/references/troubleshooting.md`, fix the cause, then follow `ftm next`.
- Jobs (`train`, `export`, `eval`) return `status: running` and a job id. Wait with
  `ftm job wait <job_id>` (blocks up to 540 s; give the Bash call a 600000 ms timeout), repeating
  while it says `running`. For long training runs you may instead start the wait with
  `run_in_background` and continue when notified. Only one heavy job runs at a time.
- Your working files (judge input, ratings, synthetic batches) go under
  `<home>/projects/<name>/`; `<home>` is `data.home` from `ftm doctor` or `ftm status`.

## Rules that keep the loop honest (anti-Goodhart)

1. Never edit `spec.yaml`, the rubric, the checks, `data/golden.jsonl` or `golden.lock.json` in
   the middle of the loop. If the user wants a different goal, that is a new project (`/ftm:start`).
2. Never train on golden items, never show golden inputs to the data-generator, never copy them
   into briefs. Use the paraphrased failure categories from `feedback.md` only.
3. Exactly ONE change per round, stated as a falsifiable hypothesis in `ftm plan`. Two changes at
   once make the result unreadable.
4. Always compare against the champion, never against the previous round. The engine's accept
   rule decides; do not argue with it or re-run a round hoping for a better number.
5. Never tell a judge which output is the candidate, and never open `judge/key.json`.
6. Report rejected rounds plainly. A rejection is information, not a failure to hide.

## The loop

Repeat the round below until one of the stop conditions holds.

### 1. Where are we?
Run `ftm next --project <name>` (omit `--project` if there is only one project).
- `state: decided` → go to 2.
- `state: paused` → read `data.pause_reason`; explain it to the user (plateau = 3 rejections in a
  row; disk = free space below the 3 GB reserve plus a 2 GB margin, i.e. 5 GB, exact numbers in
  the reason; `repeated failure: <code>` = the same job failed 3 times in a row this round, see
  `data.last_job_error`). Ask (AskUserQuestion) "Resume with a different strategy
  (Recommended)" / "Stop here". Resume only on their word: `ftm resume --project <name>`. After
  a repeated failure, resume returns to `data.resume_state`; then fix the cause or re-plan the
  round (below) instead of retrying the same job a fourth time.
- A job is running (`status: running`) → `ftm job wait <job_id>`, then run `ftm next` again.
- `data.last_job_error` present (`status: needs_action`; the last job failed, went stale or was
  cancelled, e.g. while the session was closed) → tell the user in two lines what failed
  (`kind`, `code`, `message`), read `hint` and `log_tail`, look the code up in
  troubleshooting.md and fix the cause, then do what `next_actions` says (the safe retry). If
  this round's plan itself causes the failure (e.g. an override that runs out of memory),
  `next_actions` also offers a re-plan: `ftm plan --hypothesis "<new sentence>" --change k=v
  --project <name>` replaces the round's plan and keeps its data; then go to step 4. Tell the
  user before re-planning.
- `error.code` / `last_job_error.code` `MODEL_MISSING` or `NOT_EXPORTED` in `exported`..`rated`
  → the round's Ollama model was removed: `ftm export --reexport --project <name>` rebuilds the
  same quant and keeps the round's results; wait, then `ftm next`.
- `state: spec` or `golden_frozen` → the first-time setup is unfinished (no data or no
  baseline yet). Read `${CLAUDE_PLUGIN_ROOT}/skills/start/SKILL.md` and continue it from Step 4
  (`spec`) or Step 6 (`golden_frozen`), then come back here.
- Any other state → jump to the matching step below (`round_planned` → 4, `data_built` → 5.1,
  `trained` → 5.2, `exported` → 5.3, `evaluated` → 6, `judged` → 7, `rated` → 8).

Done when: you know the state and the step to run.

### 2. Read the feedback and choose ONE change
1. Read `data.feedback_md` (`rounds/rNNN/feedback.md`) fully.
2. Read `${CLAUDE_PLUGIN_ROOT}/references/loop-playbook.md` the first time in a session, and use
   its symptom → change table. Start from the "Suggested next change" section; deviate only with
   a reason you can state in one sentence.
3. Pick exactly one: **data** (targeted synthetic rows for the worst failure cluster, or more
   real/feedback rows), **hyperparameter** (`epochs`, `learning_rate`, `lora_r`/`lora_alpha`), or
   **hardware** (`batch_size`/`grad_accum`, `seq_len`).
4. Write the hypothesis as one sentence: "If <change>, then <metric> improves because <cause>."

Done when: you have one change and one hypothesis sentence.

### 3. Plan the round
Run `ftm plan --hypothesis "<sentence>" --project <name>` and, for a hyperparameter or hardware
change, add `--change key=value` for one setting (e.g. `--change epochs=3`; paired keys count
as one setting: `--change lora_r=32 --change lora_alpha=64`, or `batch_size` with `grad_accum`).
A data change has no `--change`.

Done when: the envelope says `Planned round N.` Remember N. (`Re-planned round N.` means you
replaced the current round's plan from `round_planned` / `data_built`; rebuild with step 4.)

### 4. Targeted data (data changes only; optional for others)
Read `${CLAUDE_PLUGIN_ROOT}/references/data-generation.md` if you have not this session.
1. From `feedback.md`, take the worst failure clusters (paraphrased categories, never raw golden
   text). Size: 40-120 new rows, in batches of 20-40.
2. Spawn one `ftm:data-generator` agent per batch, all in the same message. Each brief gives:
   spec path `<home>/projects/<name>/spec.yaml`, output path
   `<home>/projects/<name>/inbox/rNNN/syn-rNNN-b<k>.jsonl`, round N, count, the failure category it
   targets, the diversity axis values, and optionally up to 3 examples copied from the previous
   round's `rounds/r<N-1>/train.jsonl` (never from golden or eval files).
3. Read ~3 random rows of each returned file; regenerate any batch that breaks the format.
4. `ftm data add <home>/projects/<name>/inbox/rNNN --source synthetic --round N --project <name>`.
5. `ftm data build --project <name>`. If it returns `needs_action` (too few rows), generate more
   and build again.

For non-data changes just run `ftm data build --project <name>` (it also folds in user
corrections as `feedback` rows).

Done when: `ftm data build` returns `status: ok`.

### 5. Train → export → evaluate
1. `ftm train --project <name>` → wait until done. Tell the user it started and roughly how long
   the previous round took (from `telemetry.json` if present).
2. `ftm export --project <name>` → wait until done (merges, converts to GGUF, quantizes, registers
   the model in Ollama, benchmarks speed).
3. `ftm eval --project <name>` → wait until done (runs every golden item through Ollama, applies
   the deterministic checks).

On a failed job, follow troubleshooting.md (OOM, NaN loss, Ollama down, converter errors, disk),
then `ftm next`. Do not change the plan to work around a failure without telling the user.

Done when: `ftm next` reports `state: evaluated`.

### 6. Judge (parallel judge agents)
1. `ftm judge packet --project <name>`. `data.assignments` has one entry per packet:
   `packet` (path), `n` (items), `instruction` (the judge prompt), `save_result_as` (path).
2. Spawn one `ftm:judge` agent per assignment, all in one message. The prompt is the
   assignment's `instruction` text, unchanged. Add nothing: no opinions, hints, or which side is
   the candidate.
3. Write each judge's reply, verbatim, to its `save_result_as` path.
4. Run `ftm judge record --file <save_result_as> --project <name>` for each file (results merge by
   item id). Earlier files return `needs_action` with the ids still unjudged; that is expected.
   If a file is rejected (invalid JSON, wrong ids, missing axes), re-run that one judge once and
   record again.

Done when: the last `ftm judge record` returns `status: ok`.

### 7. Spot-check with the user
Skip with `ftm rate record --skip --project <name>` when the user is away, said not to be
disturbed, or asked for unattended rounds.

Otherwise:
1. `ftm rate sample --project <name>` → `data.items` (about 5, already shortened for display;
   each has `id`, `input`, `output`, `reference`, `failed_checks`, `judge_evidence`). The engine
   picks the items where the automatic signals are weakest.
2. For each item, show the input, the output and any failed checks in your message (do not show
   the judge's opinion first; it biases the user). Then ask with AskUserQuestion, up to 4 items per call, one
   question per item: header "Item k", options "Good", "Okay", "Bad". The automatic "Other" lets
   the user type a comment or a corrected output.
3. Map Good → 5, Okay → 3, Bad → 1. If "Other" text is a corrected output, store it as
   `correction` (rating 1 unless they say otherwise); otherwise store it as `comment` and ask
   which rating applies only if it is unclear. Spot-check items come from the frozen exam, so
   their corrections inform `feedback.md` but are never trained on (the build drops them as
   golden duplicates); corrections given through the MCP `rate_output` tool do become training
   rows. Do not promise the user otherwise.
4. Write `<home>/projects/<name>/rounds/rNNN/ratings-input.json` as a JSON array of
   `{"id": "...", "rating": 1-5, "comment": "...", "correction": "..."}` (omit empty fields).
5. `ftm rate record --file <that path> --project <name>`. If the user says this round must not
   ship whatever the numbers say, add `--veto`.

Done when: `ftm rate record` returns `status: ok`.

### 8. Decide and report
1. `ftm decide --project <name>`.
2. Report the round in exactly 3 lines:
   - `Round N: ACCEPTED|rejected - <hypothesis>`
   - `score X (champion Y), checks X%, win rate X%, Z tok/s, quant Q`
   - `Next: <the suggested next change from the new feedback.md, in a few words>`

Done when: the decision is reported. Then start again at 1.

## Stop conditions

Stop the loop (and say why in one line) when any holds:
- the user says stop, or the requested number of rounds is done;
- the state is `paused` and the user did not choose to resume;
- `ftm plan` returns error code `CAP` (hard cap of 30 rounds);
- every acceptance criterion is met (`metrics.by_criterion[*].met`) - ask whether to keep going.

## Stopping and resuming

All state lives on disk under the ftm home: `project.json` (state machine), `rounds/`,
`ledger.jsonl`, and the job records. Nothing is lost if the session ends, even mid-training: a
running job keeps going in the background. To resume later, run `/ftm:improve` (or just
`ftm next --project <name>`); the engine recovers stale or finished jobs and tells you the next
step. To stop a running job on purpose: `ftm job cancel <job_id>` (only when the user asks).
