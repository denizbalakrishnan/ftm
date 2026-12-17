# Troubleshooting

Look up the `error.code` from the envelope (or the job's `error.code`), fix the root cause, then
follow `ftm next`. Always read `error.hint` first: it is specific to the failure. For failed jobs,
`data.log_tail` has the last log lines; the full log is `<home>/jobs/<job_id>.log`.

## Contents
- General recovery
- Training (OOM, NaN, slow)
- Export (converter, quantizer, Ollama)
- Evaluation and serving
- Data and spec
- Disk
- Jobs (stale, stuck, cancelled)
- Setup

## General recovery

1. `ftm next --project <name>`: repairs a stale or finished job's state and offers a safe retry.
   After a failed, cancelled or stale job it returns `status: needs_action` with
   `data.last_job_error` (`kind`, `code`, `message`, `hint`, `status`, `log_tail`) until the next
   job starts; its `next_actions` are the retry (plus a re-plan option in `round_planned` /
   `data_built`).
2. Fix the cause before retrying. Retrying a non-retryable error (`retryable: false`) gives the
   same result.
3. Tell the user what failed, why, and what you changed, in two lines.
4. Never delete `project.json`, `golden.jsonl`, `golden.lock.json` or round folders to "unstick"
   the engine. `GOLDEN_TAMPERED` means someone did; restore from backup or start a new project.
5. **`paused` with `pause_reason: "repeated failure: <code>"`**: the same job kind failed 3 times
   in a row in this round. Do not retry again. Explain the code and hint to the user and ask how
   to proceed: fix the cause (table below), re-plan the round if its plan causes the failure
   (`ftm plan --hypothesis "..." --change k=v`, allowed after `ftm resume` returns to
   `round_planned` / `data_built`), or stop. `ftm resume` returns to `data.resume_state`.

## Training

| Symptom / code | Cause | Fix |
|---|---|---|
| `OOM`, or `telemetry.oom_retries` > 0 | Sequence or batch too large for free VRAM (CUDA or Apple MPS) | The worker already retries up to 2×: halves `batch_size` (batch > 1) or `seq_len` (batch 1, min 512), doubling `grad_accum`. If it still fails: close GPU-heavy apps, `ollama stop` resident models, then retry; if it repeats, re-plan the round (`ftm plan --hypothesis "..." --change lora_r=<half>` or `--change seq_len=512`; works in `round_planned` / `data_built`). |
| `NAN_LOSS` (NaN / inf loss) | fp16 overflow, too high learning rate, or empty/garbage targets | The worker restarts once in fp32 when it sees NaN early. If it still fails, check `train.jsonl` for empty targets and plan `--change learning_rate=<half>`. |
| `TEMPLATE_MISMATCH` / `TEMPLATE_SWAPPED` | The training chat template diverged from the serving template (engine or trl version problem) | Not data-related: re-run `ftm setup` to restore the pinned packages; if it persists, report it with the log tail. |
| `NO_GPU` during training | torch in the train venv cannot see the GPU (driver update, wrong wheel, or `CUDA_VISIBLE_DEVICES` hides it) | `ftm doctor` (its `nvidia_note` says if `CUDA_VISIBLE_DEVICES` hides every GPU), then `ftm setup` to rebuild the venv. |
| `LOW_UNIFIED_MEMORY` | Apple Silicon Mac with < 16 GB unified memory (fp32 weights alone ~8.1 GB) | Not fixable by settings: use a 16 GB+ Mac or an NVIDIA machine. `ftm train --smoke` still runs. |
| warning "has no bf16; training in fp16 instead" | bf16 was chosen but the card torch sees is older than compute capability 8.0 | Harmless; if a `--change precision=bf16` caused it, re-plan without it. |
| Very slow training | Other apps using the GPU, laptop on battery, thermal throttling | Plug in, close apps, check `nvidia-smi`. 4 GB cards are slow by nature. |
| `NO_TRAIN_DATA` / `NOT_ENOUGH_DATA` | Too few rows after removing golden and duplicates | Generate or import more rows (≥ 50 training rows). |
| `BAD_OVERRIDE` | `--change` key or value not allowed, or `precision` this GPU cannot run (e.g. bf16 below compute capability 8.0) | Use a key from the hint (e.g. `epochs`, `learning_rate`, `lora_r`, `seq_len`, `batch_size`, `grad_accum`) within its range. |
| `NO_TRAIN_ENV` | Training venv missing or broken | `ftm setup` (it rebuilds the venv). |

## Export

| Symptom / code | Cause | Fix |
|---|---|---|
| `CONVERTER_FETCH`, `NO_GIT` | Could not fetch the llama.cpp converter (git missing, no network, GitHub blocked) | Install git, check network/proxy, retry the export. |
| `CONVERTER_INCOMPLETE` | Sparse checkout missing files | Delete `<home>/tools/llama.cpp-<tag>` (ask first) and retry; it is re-fetched. |
| Converter BPE / tokenizer error ("BPE pre-tokenizer was not recognized") | Converter version does not know this tokenizer hash | The engine pins the converter to the llama.cpp tag Ollama vendors; update Ollama, then retry. Report the log tail if it persists. |
| `BAD_GGUF` | Conversion produced an unreadable file | Usually disk full during write: check free space, retry. |
| `CONVERT_FAILED` / `MERGE_FAILED` | The converter or the adapter merge failed (low RAM/disk, package mismatch) | Read the log tail; free RAM/disk and retry; if it repeats, `ftm setup`, then retry. |
| `NO_BASE_MODEL` / `NO_TOKENIZER` | The base model download is missing or incomplete | `ftm setup` (it resumes the download), then retry the export. |
| `NO_ADAPTER` | The round has no trained adapter (deleted, or training never finished) | Follow `ftm next`; retrain the round. |
| `OLLAMA_CREATE` | `ollama create` failed or timed out while copying the GGUF | Check free disk and `ollama list`, then retry the export. |
| `BENCH_FAILED` | Ollama could not run any quant (usually memory) | Close GPU/RAM-heavy programs, `ollama ps`, retry the export. |
| Only Q8_0 offered | Ollama's `llama-quantize` not found | Update/reinstall Ollama; Q8_0 still works but is larger and slower. |
| `OLLAMA_DOWN` / `OLLAMA_ERROR` during `ollama create` | Ollama not running or rejected the model | Start Ollama, check `ollama list`, retry the export. |
| `NO_OLLAMA_CLI` (doctor) | An Ollama server answers (Docker, remote) but there is no local `ollama` command | Export needs the ollama CLI and server on this machine (it creates models from GGUF files on this disk): install Ollama here. Serving existing models (ask / MCP) still works. |
| `NO_EXPORT_RECORD` | `ftm export --reexport` but the round has no export.json `chosen_quant`, so the evaluated quant is unknown | Not retryable: do not re-export blindly. Restore `rounds/rNNN/export.json` if you have it; otherwise ask the user whether to start a new round. |
| `REEXPORT_QUANT_MISMATCH` / `BAD_QUANT` | A re-export was asked for a different, several or unknown quant | Run plain `ftm export --reexport` (it rebuilds the recorded quant). |
| `REEXPORT_UNAVAILABLE` | The round's quant is not Q8_0 and Ollama's `llama-quantize` is missing | Update/reinstall Ollama (`ftm doctor`), then retry `ftm export --reexport`. |
| Low RAM, process killed during merge | The CPU merge needs ~8 GB RAM | Close other programs and retry. |

## Evaluation and serving

| Symptom / code | Cause | Fix |
|---|---|---|
| `OLLAMA_DOWN` | Ollama not running or wrong URL | Start Ollama; check the plugin option `ollama_url` (default `http://127.0.0.1:11434`). |
| `OLLAMA_TIMEOUT` / `EVAL_TIMEOUT` | First request loads the model; slow GPU; huge `max_tokens` | Retry once; if repeated, check `ollama ps` and GPU memory. |
| `MODEL_MISSING` / `NOT_EXPORTED` | The round's Ollama model was removed (`ollama rm`, Ollama store reset) | `ftm export --reexport --project <name>` (state `exported`..`rated`; `ftm next` offers it, first when the last job failed with this code). It rebuilds the same quant from the kept adapter and keeps the round's eval/judge/rating results; then follow `ftm next`. Plain `ftm export` needs state `trained` and fails with `WRONG_STATE`. |
| Outputs contain `<think>` | Template mismatch | The engine bakes a non-thinking template into the Ollama model; re-export. Report it if it persists. |
| MCP `ask` fails in Claude Code | MCP server not started | `/mcp` shows server status; the server needs `uv` on PATH and Ollama running. |
| `NO_MODELS` / `NO_MODEL` (MCP) | No project (or not this one) has a champion yet | Finish a baseline with `/ftm:start`. |
| `UNKNOWN_OUTPUT` (MCP) | `rate_output` got an id that `ask` never returned | Use the `output_id` from the `ask` result. |
| `BAD_GOLDEN` | A golden row lacks a user or assistant turn | The golden file was edited; restore it, or start a new project. |

## Data and spec

| Code | Cause | Fix |
|---|---|---|
| `BAD_SPEC` | spec.yaml problems (all listed) | Fix every listed problem in the draft and re-run `ftm init --spec`. |
| `BAD_CHECK` | A check is misconfigured (bad regex, missing value) | Fix the check in the draft spec (before `init`); after the golden freeze, start a new project. |
| `BAD_DATA` / `BAD_DATA_FORMAT` / `BAD_JSONL` / `BAD_MESSAGES` | Rows in the wrong shape | Convert to one of the accepted formats (see data-generation.md) and re-add. |
| `NO_DATA_FILES` | Path does not exist or folder has no .jsonl/.csv/.json | Check the path; use an absolute path. |
| `NO_GOLDEN`, `GOLDEN_FROZEN`, `FROZEN` | Golden set not frozen yet / already frozen | Follow `ftm next`; never re-freeze after the baseline. |
| `BAD_JUDGMENTS` / `BAD_JSON` | Judge output invalid | Re-run that judge; see judging.md. |
| `NO_PACKETS` / `NO_EVAL` | `judge record` before `judge packet`, or no eval outputs yet | Follow `ftm next` (eval, then `judge packet`). |
| `NO_FILE` | The `--file` path does not exist | Quote the path (Windows backslashes) and check it. |
| `NO_PROJECT` | No project yet, or a wrong `--project` name | `ftm status` lists projects; new ones come from `/ftm:start`. |
| `EXISTS` | `ftm init` for a name that already exists | Pick another `name` in the draft spec (Recommended). `--force` only with the user's OK: it deletes nothing, it moves the old project to `projects/<name>.old-<stamp>` (`data.archived_to`) and starts fresh. The old model stops being served (`data.unregistered_model`), and the new project's exports reuse its Ollama tags, so restoring the old folder later restores its data, not its Ollama models. |
| `ARCHIVE_FAILED` | `init --force` could not move the old project folder | A file in it is open in another program; close it and retry. |
| `NO_HYPOTHESIS` | `ftm plan` without a one-sentence hypothesis | Pass `--hypothesis "If ..., then ... because ..."`. |
| `BAD_RATINGS` / `NO_RATINGS` | Ratings file wrong or empty | Array of `{"id","rating","comment","correction"}` with ids from `rate sample`; or `--skip`. |
| `WRONG_ROUND` | `--round` does not match the project (a re-plan must name the current round) | Omit `--round`. |
| `BUSY` | A job is running (another heavy job, `init --force` on a project with a job, `prune` during a job), or `project.json` changed between loading and claiming it | Wait for it (`ftm job wait <id>` from `next_actions`), then retry; for "changed meanwhile", run `ftm next` and follow it. |

## Disk

- `DISK` (doctor): not enough free space for setup + the first export + the 3 GB reserve.
- `paused: disk`: `ftm decide` pauses when free disk is below the 3 GB reserve plus a 2 GB margin
  (5 GB; `pause_reason` gives the exact numbers).
- Either way: run `ftm prune --dry-run`, show the user, prune with their OK; remove old Ollama
  models they no longer need (`ollama rm`, ask first, never the current round's model: if that
  happens, see `MODEL_MISSING`); empty the recycle bin only if the user does it. Then `ftm resume`
  (for the pause). To move the home to a bigger drive, see `HOME_PATH` below for which setting to
  change.
- `ftm prune` refuses with `BUSY` while any job runs (an export reads `export_tmp`); prune after it.
- Each export needs ~7 GB of temporary space; it is removed afterwards. A crash mid-export can
  leave `rounds/rNNN/export_tmp/`: the next export of that round clears it, and `ftm prune`
  removes it for older rounds.

## Jobs

| Situation | Meaning | Fix |
|---|---|---|
| `job status` says `stale` | Worker died (reboot, crash, killed) without finishing; or its pid is held by a process that cannot be verified as the job's (`alive_unverified: true`) and the heartbeat is older than 540 s | `ftm next` resets the state and reports it in `data.last_job_error`; retry the step. |
| `job wait` keeps saying `running` with no progress for a long time | Worker hung or GPU stalled | Check the log tail; if nothing moved for > 10 min, `ftm job cancel <id>` (tell the user) and retry. |
| `SPAWN_FAILED` | Could not start the worker process | Check that the train venv exists (`ftm doctor`), antivirus blocks, then retry. |
| `FAILED` / `STALE` / `CANCELLED` from `job wait` | The worker died without writing its own error code | Read `data.log_tail` (full log: `<home>/jobs/<job_id>.log`), then `ftm next`. |
| `JOB_IO` | A job record file is locked (antivirus, indexer) | Retry in a moment. |
| `CRASH` | Engine bug (unexpected exception) | Not retryable as-is: report it with the stderr traceback; `ftm next` shows a safe state. |
| PC slept during training | Job is stale or failed | Retry after disabling sleep. |

## Setup

| Code | Cause | Fix |
|---|---|---|
| `SETUP_START` / `SETUP_VERIFY` | Venv creation or package install failed, or torch cannot see the GPU | Read `log_tail`: network/proxy errors → retry; CUDA not available → driver too old (doctor `DRIVER`). |
| `SETUP_MODEL` | Base model download failed | Check access to huggingface.co; retry (downloads resume). |
| `SETUP_CONVERTER` | The llama.cpp converter does not start in the train venv | Not retryable: report it with the log tail (a converter dependency is missing). |
| `HOME_PATH` | Windows home too long (> 60 characters) | Follow the hint. If doctor's `data.hardware.home_source` is `env`, the home comes from the plugin's `home` option (passed as `FTM_HOME`), which overrides `ftm config set home`: ask the user to change that option in `/plugin` (e.g. to `C:\ftm`), then run `ftm doctor` again. Otherwise, with the user's OK, `ftm config set home C:/ftm`. |
| `NO_GPU` on an Intel Mac (scope setup) | No PyTorch wheels exist for Intel macOS | Not supported; use an Apple Silicon Mac, or Linux/Windows with an NVIDIA GPU. |
