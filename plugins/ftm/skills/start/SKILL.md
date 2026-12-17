---
name: start
description: Sets up a new personal fine-tuned model end to end with ftm - checks the hardware, installs the training stack, interviews the user into a measurable spec, imports their real examples, generates synthetic data, freezes a golden eval set, measures the untuned baseline, then hands over to the improvement loop. Use when the user wants to fine-tune, train or "make their own" small local model for a task, asks to create a new ftm project, or runs /ftm:start. Not for continuing or resuming an existing project's training rounds (use ftm:improve), and not for checking results, disk use or connecting the model to apps (use ftm:status).
argument-hint: "[short description of the task]"
allowed-tools: Bash(uv --version) Bash(UV_PROJECT_ENVIRONMENT=* uv run --frozen --quiet --project * ftm *) Read
---

# ftm: start a new model

The user wants a small local model (Qwen3-1.7B, fine-tuned on their GPU) that is good at **their**
task. You run the `ftm` engine, interview the user, and build the data. The engine decides the
state machine; you follow it.

Task hint from the user (may be empty): $ARGUMENTS

## How to run the engine

In this skill, `ftm <command>` always means this exact Bash command (one line):

```bash
UV_PROJECT_ENVIRONMENT="${CLAUDE_PLUGIN_DATA}/venv" FTM_HOME="${user_config.home}" OLLAMA_HOST="${user_config.ollama_url}" uv run --frozen --quiet --project "${CLAUDE_PLUGIN_ROOT}/engine" ftm <command>
```

(PowerShell only, if there is no Bash: `$env:UV_PROJECT_ENVIRONMENT="${CLAUDE_PLUGIN_DATA}/venv"; $env:FTM_HOME="${user_config.home}"; $env:OLLAMA_HOST="${user_config.ollama_url}"; uv run --frozen --quiet --project "${CLAUDE_PLUGIN_ROOT}/engine" ftm <command>`.)

- `--project <name>` goes **after** the subcommand: `ftm data stats --project notes2json`.
- Put every path argument in double quotes (`--file "C:\ftm\...\result-1.json"`): the engine
  returns Windows paths with backslashes, and unquoted backslashes are eaten by Bash.
- Every command prints one JSON envelope: `status` (`ok | error | needs_action | running`),
  `summary`, `data`, `next_actions`, `artifacts`, and on errors `error.code` / `error.hint` /
  `error.retryable`. Read `summary` and `next_actions` before deciding anything.
- On `status: error`: read `error.hint`, look the code up in
  `${CLAUDE_PLUGIN_ROOT}/references/troubleshooting.md`, fix the root cause, then retry. Never retry
  blindly when `retryable` is false.
- When unsure what to do next, run `ftm next --project <name>` and do what it says.
- Waiting for a job: `ftm job wait <job_id>` blocks up to 540 s. Give that Bash call a 600000 ms
  timeout, or run it with `run_in_background` and keep working (e.g. interviewing) until notified.
  Repeat while it returns `status: running`.
- The first call creates the engine's small Python env (~1 minute). That is normal.

Working files you write (drafts, judge output, ratings, synthetic batches) go under the ftm home,
never into the user's repository. `<home>` is `data.home` from `ftm doctor`.

## Step 1 - Preflight and doctor

1. Run `uv --version`. If it fails, uv is missing: tell the user to install it themselves
   (Windows: `winget install --id=astral-sh.uv -e`; macOS/Linux: see https://docs.astral.sh/uv/)
   and to restart Claude Code. Stop here until it works.
2. Run `ftm next`. If it names an existing project:
   - state `spec` or `golden_frozen`, or `data.champion_round` is null (the first-time setup was
     interrupted): offer to finish it here (Recommended) or start a second project. To finish
     it, run `ftm doctor` (Step 1.3) and check the setup (Step 2), then resume at Step 4 for
     `spec`, Step 6.2 for `golden_frozen`, or the Step 6 sub-step matching any later round-0
     state (`exported` → 6.3, `evaluated` → 6.4, `judged` → 6.5, `rated` → 6.6; running job →
     `ftm job wait <id>`).
   - otherwise ask (AskUserQuestion) whether to continue it with `/ftm:improve` (Recommended) or
     start a second project. Continue only for a new project.
3. Run `ftm doctor`. Read `data.hardware`, `data.hardware.blockers`, `data.home`,
   `data.train_env_installed`, and `data.train_config_preview`.
   - Blockers (no usable GPU, old driver, Ollama missing, low disk, long Windows home path):
     explain each in plain words using `${CLAUDE_PLUGIN_ROOT}/references/hardware.md`, tell the
     user exactly what to do, and stop until they say it is fixed; then re-run `ftm doctor`.
   - A long Windows home path (`HOME_PATH`), or `DISK` where the fix is moving the home: check
     `data.hardware.home_source`. If it is `env`, the home comes from the plugin's `home` option,
     which overrides `ftm config set home` (that command would save but change nothing): ask the
     user to change the option in `/plugin` (e.g. to `C:\ftm`), then re-run `ftm doctor`.
     Otherwise propose `ftm config set home C:/ftm` and run it only after the user agrees.
   - Platform blockers that no setting fixes: `NO_GPU` on an Intel Mac (no PyTorch wheels),
     `LOW_UNIFIED_MEMORY` (Apple Silicon under 16 GB), `NO_OLLAMA_CLI` (Ollama runs in Docker or on
     another machine; export needs it installed here). Explain and stop; do not use `--force`.
   - Tell the user in 2-3 lines what was detected (GPU, usable VRAM, tier, free disk) and what that
     means (e.g. "4 GB VRAM: training works, with examples up to 1024 tokens").

Done when: `ftm doctor` returns `status: ok` with no blockers.

## Step 2 - Install the training stack (runs in the background)

Skip if `data.train_env_installed` is true.

1. Tell the user setup downloads about 9 GB once (PyTorch + training libraries + the base model)
   and ask to proceed (AskUserQuestion: "Install now (Recommended)" / "Not now").
2. Run `ftm setup`. It returns `status: running` and a job id.
3. Start `ftm job wait <job_id>` with `run_in_background`, and go straight to Step 3: the
   interview does not need the training stack.

Done when: the setup job ends with `status: ok` (check before Step 6). On failure read
`error.hint` and `data.log_tail`, fix, and re-run `ftm setup`.

## Step 3 - Interview (one question per turn)

Goal: a `spec.yaml` with a task, formats, 3-7 measurable acceptance criteria, deterministic
checks and an anchored rubric. Read `${CLAUDE_PLUGIN_ROOT}/references/interview.md` now for the
question bank, the spec template and good/bad acceptance-criteria examples.

Rules:
- Ask exactly ONE question per turn with AskUserQuestion. Put your recommended option first and
  mark it "(Recommended)". Offer 2-4 concrete options; the tool adds "Other" for free text.
- Never ask what you already know: hardware, OS, disk, and anything the user already said
  (including `$ARGUMENTS`). Infer, state the inference, and move on.
- Follow the dependency order; each answer narrows the next question:
  1. **Task**: what goes in, what comes out, who uses it and when.
  2. **Input / output format**: JSON (with schema) or text; typical input length; output length.
  3. **Success criteria**: what makes an output correct, what makes it unusable, what is
     acceptable-but-not-great. Turn these into acceptance criteria and checks.
  4. **Examples and data sources**: do they have real examples (files, exports, logs)? Where?
     Roughly how many?
  5. **Style preferences**: tone, length, wording, language, things to always/never do.
  6. **Constraints**: privacy (what may never appear in outputs), speed needs, edge cases.
- Stop asking once every spec field can be filled with confidence; usually 6-10 questions.
- Prefer deterministic checks (`json_valid`, `json_schema`, `regex`, `not_regex`, `max_chars`,
  `field_match`, `exact_match`) for everything a program can verify; use rubric axes for the rest.

Then:
1. Get the template: `ftm init --template` (`data.template`). Write the spec to
   `<home>/drafts/<name>.spec.yaml` (`name`: 2-32 chars, lowercase letters, digits, dashes).
2. Show the user a short summary: task, format, each acceptance criterion with its threshold, the
   checks, the rubric axes with their 1/3/5 anchors, and the system prompt. Ask (AskUserQuestion):
   "Looks right (Recommended)" / "Change something". Apply changes and ask again until confirmed.
3. Run `ftm init --spec <home>/drafts/<name>.spec.yaml`. On a spec error, fix every listed
   problem and retry. On `EXISTS`, pick another `name` (Recommended). Use `--force` only if the
   user explicitly wants to replace that project: it moves the old one to
   `projects/<name>.old-<stamp>` (`data.archived_to`, nothing deleted) and refuses with `BUSY`
   while one of its jobs runs.

Done when: `ftm init` returns `status: ok` and the user confirmed the summary.

## Step 4 - Data

Target: about 300 training rows (the engine's `RECOMMENDED_TRAIN_ROWS`) plus 40 for the golden
eval set, so about 340 rows in total. Real rows always come first; synthetic rows fill the rest.

### 4a. Real data
1. Ask for file or folder paths of real examples (skip if the user said they have none).
2. You may Read the files to understand their shape. Never open `.env`, key, credential, token or
   password files, browser profiles, or anything that looks like a secret store; skip them and
   say so. If a file contains secrets or personal data the model should not learn, tell the user
   and ask before importing it.
3. Supported formats: records JSONL (`messages`), `{"prompt","completion"}` or
   `{"input","output"}` JSONL, CSV with `input,output` columns, or a folder of those. If the data
   is in another shape, write a converted JSONL under `<home>/drafts/` first (keep the originals
   untouched) and import that.
4. Run `ftm data add <path> --source real --project <name>`. If `data.invalid` lists rows, show
   the reasons and fix or drop them with the user's agreement; never drop silently.

### 4b. Synthetic data (parallel batches)
Read `${CLAUDE_PLUGIN_ROOT}/references/data-generation.md` for the axes and the brief format.

1. Compute the gap: `need = 340 - data.total_rows` (from `ftm data stats --project <name>`; real
   rows are `data.by_source.real`). If it is ≤ 0, skip to Step 5.
2. Pick 4-8 diversity axes for this task (input length, topic, difficulty, edge cases, noise,
   phrasing style, ...) and split `need` into batches of 20-40 rows, each with a different
   combination of axis values.
3. Spawn one `ftm:data-generator` agent per batch, **all in the same message** (parallel). Each
   brief gives: the spec path `<home>/projects/<name>/spec.yaml`, the output path
   `<home>/projects/<name>/inbox/r000/syn-r000-b<k>.jsonl`, round `0`, the count, the axis values,
   and up to 3 short real examples quoted in the brief (none if there are none).
4. When they return, Read ~3 random rows from each file. Discard a batch that breaks the output
   format or copies the examples; regenerate it.
5. Run `ftm data add <home>/projects/<name>/inbox/r000 --source synthetic --round 0 --project <name>`.
6. Run `ftm data stats --project <name>` and report counts by source to the user.

Done when: total rows ≥ 340 (or the user accepted fewer; the engine needs at least 50 training
rows after the golden set is taken out).

## Step 5 - Freeze the golden set

1. Tell the user: 40 items (mostly real) are set aside as a fixed exam. They are never trained on
   and never change, so every round is measured on the same questions.
2. Run `ftm data freeze-golden --project <name>`.

Done when: the envelope reports the frozen count (≥ 12).

## Step 6 - Baseline (round 0 = the untuned base model)

1. Make sure the setup job finished (`ftm job status <setup_job_id>` → `done`).
2. `ftm baseline --project <name>` → `ftm job wait <id>` until done (exports the base model to
   Ollama, several minutes the first time).
3. `ftm eval --project <name>` → `ftm job wait <id>` until done.
4. Judge: `ftm judge packet --project <name>`. For each entry of `data.assignments`, spawn one
   `ftm:judge` agent (all in one message) whose prompt is the entry's `instruction`, unchanged.
   Write each reply verbatim to the entry's `save_result_as` path, then run
   `ftm judge record --file <save_result_as> --project <name>` per file (earlier files return
   `needs_action` listing ids still unjudged; the last returns `ok`). Re-run a judge once if its
   file is rejected.
5. Spot-check: `ftm rate sample --project <name>`, then ask the user about each item (procedure in
   `${CLAUDE_PLUGIN_ROOT}/skills/improve/SKILL.md`, section "7. Spot-check with the user"). If the user is away or asked
   not to be disturbed, run `ftm rate record --skip --project <name>` instead.
6. `ftm decide --project <name>` (round 0 is always accepted: it becomes the first champion).

Done when: `ftm decide` returns `status: ok` for round 0.

## Step 7 - Hand over

Report in 3-4 lines: baseline check pass rate, quality, tokens/s, which acceptance criteria are
already met, and the biggest weakness from `rounds/r000/feedback.md`. Then tell the user the
improvement loop is next and continue with the `ftm:improve` skill (it plans round 1 from
`feedback.md`). The user can stop at any time; all state is on disk and `/ftm:improve` resumes.
