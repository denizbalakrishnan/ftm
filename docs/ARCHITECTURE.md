# ftm architecture (the contract)

This document is the single source of truth for module boundaries, file formats and CLI
contracts. Code must match it; when they disagree, fix one of them in the same change.

## 1. Moving parts

```
Claude Code ── skills (start / improve / status) ──► `ftm` CLI (light env: mcp, httpx, pyyaml)
     │                                                   │  spawns detached jobs
     │  agents: judge (read-only), data-generator        ▼
     │                                         `python -m ftm.worker` in the TRAIN venv
     │                                         (torch, transformers, peft, trl, bitsandbytes)
     ▼                                                   │ writes GGUF, `ollama create`
MCP server `ftm mcp` (stdio, httpx only) ─────────────► Ollama (local HTTP API)
```

* **Light env**: the plugin's own uv project (`plugins/ftm/engine`). Deps: `mcp`, `httpx`,
  `pyyaml`. Runs the CLI and the MCP server. Never imports torch.
* **Train venv**: `<home>/train-venv`, created by `ftm setup` for the detected hardware.
  Workers run there with `PYTHONPATH=<plugin>/engine/src`, so they import the same `ftm` package
  (the train venv also gets `httpx` and `pyyaml`).
* **Ollama**: serving, speed benchmarking, evaluation and the Claude-facing MCP tool all go
  through the same Ollama model + template, so what is measured is what is served.

## 2. Fixed choices

| Item | Value |
|---|---|
| Base model | `Qwen/Qwen3-1.7B` @ `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` (Apache-2.0, ungated) |
| Mode | non-thinking: every final assistant turn is prefixed by `<think>\n\n</think>\n\n` |
| Method | QLoRA NF4 (CUDA) · LoRA (Apple MPS) · CPU only for `--smoke` |
| Precision | fp16 on CUDA compute capability < 8.0, bf16 on ≥ 8.0; fp32 on MPS/CPU |
| Stack | torch 2.15.0 (+cu132 on Windows/Linux CUDA), transformers 5.27.1, peft 0.22.0, trl 1.20.0, accelerate 1.16.0, datasets 5.2.0, bitsandbytes 0.51.0 |
| Export | merge on CPU (bf16) → `convert_hf_to_gguf.py` (llama.cpp tag = the one the installed Ollama vendors, fallback `b13085`) → bf16 GGUF → `llama-quantize` (Ollama-bundled) → `ollama create` |
| Serving | Ollama model `ftm-<project>:r<NNN>`; champion also copied to `ftm-<project>:latest` |

All tunables live in `ftm/defaults.py` and nowhere else.

## 3. Home directory layout

`home` resolution order: `--home` flag → `FTM_HOME` env → `~/.ftm/config.json` key `home` → `~/ftm`.
On Windows the home path must be ≤ 60 characters (HF cache + torch paths otherwise exceed MAX_PATH).
The plugin passes its `home` option as `FTM_HOME`, so when that option is set it outranks
`ftm config set home` (which then saves the config but changes nothing): change the option in
`/plugin` instead. `ftm doctor` reports where the home came from as `home_source`
(`cli | env | config | default`), and its `HOME_PATH` / `DISK` hints name the right fix.

```
<home>/
  train-venv/                     created by `ftm setup`
  hf/                             HF_HOME for all HF downloads
  tools/llama.cpp-<tag>/          sparse checkout: convert_hf_to_gguf.py, conversion/, gguf-py/
  registry.json                   {"projects": {"<name>": {"champion": "ftm-x:r002", "latest": "ftm-x:latest", "round": 2, "task": "...", "metrics": {...}, "updated": iso}}}
  jobs/<job_id>.json              job records (see §6)
  jobs/<job_id>.log
  projects/<name>/
    project.json                  state (see §5)
    spec.yaml                     task spec (see §4)
    data/real/*.jsonl             imported user data          (source=real)
    data/synthetic/*.jsonl        Claude-generated data        (source=synthetic)
    data/feedback/*.jsonl         corrections from ratings     (source=feedback)
    data/golden.jsonl             frozen eval set (never trained on)
    data/golden.lock.json         {"sha256": "...", "count": n, "frozen_at": iso, "by_source": {...}}
    rounds/r000/ ... r<NNN>/      one dir per round (see §7)
    ledger.jsonl                  append-only round ledger
    usage.jsonl                   MCP `ask` log  {"id","ts","model","prompt","system","output","tokens_per_sec"}
    usage_ratings.jsonl           MCP `rate_output` log {"output_id","ts","rating","comment","correction"}
  projects/<name>.old-<stamp>/    a project archived by `ftm init --force` (its project.json renamed to
                                  project.archived.json so it is not listed; rename both back to restore)
```

## 4. spec.yaml

```yaml
name: notes2json                 # [a-z0-9][a-z0-9-]{1,31}; Ollama model is ftm-<name>
task: "Turn messy meeting notes into a JSON list of action items."
system_prompt: "You extract action items ... Reply with JSON only."
input_description: "Free-form meeting notes, 3-40 lines."
output_description: "JSON object {\"items\": [{\"task\", \"owner\", \"due\", \"priority\"}]}"
output_format: json              # json | text
json_schema: {...}               # optional JSON Schema subset: type, properties, required, items, enum
preferences: "free-text style notes from the user; shown to the judge"
acceptance_criteria:             # 3-7, each measurable
  - id: AC-001
    description: "Output is valid JSON matching the schema"
    verify: check                # check | judge | human
    metric: check_pass_rate      # check_pass_rate | quality | score | rubric:<id> | check:<name>
    threshold: 0.95
checks:                          # deterministic graders, run on every golden item
  - {type: json_valid}
  - {type: json_schema}
  - {type: max_chars, value: 4000}
  - {type: regex, pattern: "...", name: "..."}     # must match
  - {type: not_regex, pattern: "...", name: "..."} # must not match
  - {type: field_match, path: "items[].owner", min_ratio: 0.8}  # JSON value overlap vs reference
  - {type: exact_match}          # whole output == reference (after strip)
rubric:                          # judge axes, 1-5 anchored
  - id: accuracy
    description: "Items match what the notes actually say"
    anchors: {"1": "...", "3": "...", "5": "..."}
    weight: 2
generation: {temperature: 0.2, max_tokens: 768, num_ctx: 4096}
targets: {min_tokens_per_sec: 15}
```

`ftm.spec.load_spec(path) -> Spec` validates and returns a dataclass; problems raise `SpecError`
listing every problem.

## 5. project.json (state machine)

```json
{"name": "notes2json", "created": iso, "spec_sha256": "...", "base_model": "Qwen/Qwen3-1.7B",
 "base_revision": "...", "state": "<state>", "round": 0, "champion_round": null,
 "consecutive_rejections": 0, "active_job": null, "pre_job_state": null, "overrides": {},
 "pause_reason": null, "last_job": null, "failure_streak": {}, "resume_state": null,
 "history": [{"ts": iso, "event": "..."}]}
```
* `last_job`: the last failed / cancelled / stale job, `{"id","kind","round","code","message","hint","ts"}`;
  set by the worker on failure (with the job's error), by `ftm job cancel` and by stale recovery;
  cleared when any job starts.
* `failure_streak`: `{"kind","round","code","count"}`, consecutive failures of one job kind in one
  round. `CANCELLED` / `INTERRUPTED` are reported in `last_job` but not counted; a success, a
  re-plan or `ftm resume` resets it.
* `resume_state`: set only by a repeated-failure pause: the state `ftm resume` returns to.

States and `ftm next` responses (the CLI decides; skills follow):

| state | meaning | `ftm next` tells Claude to |
|---|---|---|
| `spec` | project created, data missing | add data (`ftm data add`), then `ftm data freeze-golden` |
| `golden_frozen` | eval set frozen | `ftm baseline` (round 0 = untuned base) |
| `round_planned` | `ftm plan` done for round N | `ftm data build --round N` then `ftm train --round N` |
| `data_built` | train.jsonl ready | `ftm train --round N` |
| `training` / `exporting` / `evaluating` | job running | `ftm job wait <id>` |
| `trained` | adapter ready | `ftm export --round N` |
| `exported` | Ollama model ready | `ftm eval --round N` |
| `evaluated` | outputs + checks ready | `ftm judge packet --round N` → judge agents → `ftm judge record` |
| `judged` | judge scores recorded | `ftm rate sample` → ask user → `ftm rate record` (or `--skip`) |
| `rated` | ready to decide | `ftm decide --round N` |
| `decided` | round closed | read `rounds/rNNN/feedback.md`, generate targeted data, `ftm plan --round N+1` |
| `paused` | plateau / disk / repeated failure | ask the user; `ftm resume` or stop |

In `exported` / `evaluated` / `judged` / `rated`, `ftm next` also lists the secondary action
`only if Ollama reports MODEL_MISSING for this round's model: ftm export --reexport --project P`
(§13).

Round 0 skips plan/build/train: `ftm baseline` starts an export job for the untuned base model.
When a job ends, the worker sets the post-job state (`trained`, `exported`, `evaluated`) or, on
failure, returns to the pre-job state and records the error in `last_job`. Failed jobs:

* While `last_job` is set, `ftm next` returns `status: needs_action`, the summary
  `Last <kind> job <failed|stale|cancelled> [<code>]: <message> <hint>`, and
  `data.last_job_error = {id, kind, round, code, message, hint, ts, status, error: {code, message,
  hint}, log_tail}`. Its `next_actions` are the state's normal ones (the safe retry). In
  `round_planned` / `data_built` it adds `if this round's plan causes the failure, re-plan it:
  ftm plan --hypothesis "..." --change k=v --project P`; when the code is `MODEL_MISSING` or
  `NOT_EXPORTED` in `exported`..`rated`, `ftm export --reexport --project P` comes first.
* After `REPEATED_FAILURE_LIMIT` (3, `project.py`) consecutive failures of the same job kind in the
  same round, the state becomes `paused` with `pause_reason: "repeated failure: <code>"` and
  `resume_state` = the state the job failed back to. `ftm next` then adds `data.resume_state`,
  prefixes the summary with `Loop paused (<reason>). `, and puts `ask the user how to proceed (the
  same job kept failing)` first.
* `ftm resume` after a failure pause returns to `resume_state` (summary `Loop resumed in state X.`,
  `data.state`, next `ftm next`) and leaves `consecutive_rejections` alone. After a plateau / disk
  pause it goes to `decided` and resets `consecutive_rejections`, as before.

Re-planning: in `round_planned` / `data_built`, `ftm plan` re-plans the current round (`--round`,
if given, must equal it, else `WRONG_ROUND`). It replaces `plan.json` (adding `"replaces":
{hypothesis, changes, created}`), keeps the round's data, resets `failure_streak`, returns to
`round_planned` (history `round N re-planned: ...`) and appends the ledger entry
`{"ts","event":"replan","replanned_round":N,"from_state","previous","hypothesis","changes","last_job"}`
(deliberately without an integer `round` key: ledger entries with one are decided rounds). Rebuild
the training set (`ftm data build`) afterwards.

## 6. Jobs

`ftm.jobs.start_job(home, kind, project, round, args) -> dict` spawns
`<train-venv python> -m ftm.worker <job_json_path>` fully detached
(Windows: `DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_BREAKAWAY_FROM_JOB`, retrying
without BREAKAWAY if denied; POSIX: `start_new_session=True`), stdout/stderr → `<home>/jobs/<id>.log`.
`kind=setup` runs with the light env's interpreter instead (the train venv does not exist yet).

`<home>/jobs/<id>.json`:
```json
{"id": "train-notes2json-r001-20261217T193000Z", "kind": "train|export|eval|setup",
 "project": "notes2json", "round": 1, "args": {}, "status": "queued|running|done|failed|cancelled",
 "pid": 1234, "created": iso, "started": iso, "ended": iso, "heartbeat": iso,
 "progress": {"step": 10, "total": 120, "message": "..."}, "result": {}, "error": null, "log": "<path>"}
```
The worker owns the record after start, refreshes `heartbeat` at least every 30 s, and writes the
final `result` / `error`. Only one heavy job (train/export/eval/setup) may run at a time.

Liveness: each pid is stored with a process token (its start time: `/proc` on Linux, the process
creation time on Windows, `ps -o lstart=` on macOS/BSD), so a recycled pid is never taken for the
job. `jobs.proc_liveness` / `jobs.job_liveness` return `True` (verified alive), `False` (gone) or
`None` (a process holds the pid but cannot be verified: Windows ACCESS_DENIED, an unreadable token,
or a record without one). `job status` / `job list` records add `alive` (bool), `alive_unverified`
(bool), `stale` and `heartbeat_age_s`. A job is reported `stale` (with error code `STALE`) when:
* `running`, the pid is gone and the heartbeat is older than `STALE_SECONDS` (180 s);
* `queued`, its spawned process is gone, or it was never spawned and is older than 180 s;
* the pid is alive but unverifiable and the heartbeat (or creation time if it never started) is
  older than `UNVERIFIED_STALE_FACTOR` × `STALE_SECONDS` (3 × 180 = 540 s).
A process verified by its token is never stale. `job cancel` kills only verified processes, and
unverifiable ones only while the job is not yet stale.

Job-starting commands (`baseline`, `train`, `export`, `eval`) re-read `project.json` just before
claiming the project and refuse with `BUSY` (retryable, "Project 'X' changed meanwhile ...") if
another command changed it. If the worker cannot be spawned, the claim is rolled back (only if the
project still holds this job id); that is not counted as a job failure.

The train job pins the GPU doctor chose before torch starts: `CUDA_DEVICE_ORDER=PCI_BUS_ID` and
`CUDA_VISIBLE_DEVICES=<gpu_index>` (nvidia-smi / PCI bus index), so sizing and training use the
same card. A user-set numeric `CUDA_VISIBLE_DEVICES` is read as nvidia-smi indices by doctor and
train (GPU UUIDs and an empty value are left alone). Export needs no pin (the merge runs on CPU).

## 7. Round directory `rounds/rNNN/`

| file | writer | content |
|---|---|---|
| `plan.json` | `ftm plan` | `{"round", "hypothesis", "changes": {"epochs": 3, ...}, "created"}`; a re-plan (§5) adds `"replaces": {"hypothesis", "changes", "created"}` |
| `train.jsonl` | `ftm data build` | the exact rows trained on (records schema, §8) |
| `data_manifest.json` | `ftm data build` | counts by source, dropped rows + reasons, sha256 |
| `train_config.json` | worker | resolved TrainConfig (§9) |
| `adapter/` | worker | PEFT adapter |
| `telemetry.json` | worker | `{"peak_vram_mb", "vram_total_mb", "train_seconds", "steps", "final_loss", "loss_curve": [[step, loss]], "oom_retries", "precision", "seq_len", "batch_size", "grad_accum", "lora_r", "device", "gpu_index", "os", "vram_free_mb", "max_row_tokens", "gradient_checkpointing"}` (`gpu_index`: the pinned nvidia-smi index, null off CUDA; `vram_free_mb`: free VRAM when the run started, CUDA only; `max_row_tokens`: longest row trained, at most `seq_len`; rounds recorded before these fields get `max_row_tokens` from their `train_config.json` data stats) |
| `export.json` | worker | `{"gguf_bf16_bytes", "candidates": [{"quant","bytes","tokens_per_sec","fully_on_gpu","size_vram"}], "chosen_quant", "ollama_model", "llama_cpp_tag", "met_target", "tokens_per_sec", "fully_on_gpu", "warnings", "created", ...}`; a re-export (§13) keeps the round's `candidates`, `met_target`, `min_tokens_per_sec`, `require_gpu`, `tokens_per_sec`, `fully_on_gpu`, `created` and adds `"reexported": iso, "reexport_bench": {"tokens_per_sec","fully_on_gpu","error"}` |
| `eval/outputs.jsonl` | eval worker | `{"id","source","input","reference","output","checks": {"<name>": bool},"check_pass": bool,"check_score": 0-1,"latency_s","tokens_per_sec"}`; `input` is the user text for single-turn items and, for multi-turn items, the whole prior conversation as role-tagged messages (including the record's own system message, not the injected spec prompt). When sampling (temperature > 0) each item is answered `defaults.EVAL_SAMPLES` (3) times with seeds `SEED`, `SEED+1`, ... (`ftm eval --samples N` overrides; greedy decoding always uses 1): `output`/`checks`/`check_pass` stay the seed-`SEED` answer, the one judges, feedback and spot-checks see; the extra answers go to `samples` (with their own checks and `check_details`) and `check_pass_frac`, `checks_frac`, `check_score_mean`, `n_samples` average over all of them. A timed-out answer counts as the failed empty output it is; `summary.sample_errors` counts them, decide warns about them, and when ≥ 25% of the extra answers time out the eval fails (`EVAL_TIMEOUT`, retryable) rather than report rates that measure a busy GPU |
| `eval/summary.json` | eval worker | `{"n","eval_samples","check_pass_rate","mean_check_score","tokens_per_sec","by_check": {...}}`; rates average each item's pass fraction over its answers |
| `judge/packet-K.jsonl` | `ftm judge packet` | items for judge K (§10) |
| `judge/key.json` | `ftm judge packet` | A/B mapping per item (judges are never given this path) |
| `judge/judgments.jsonl` | `ftm judge record` | normalised judge results (§10) |
| `ratings.jsonl` | `ftm rate record` | `{"id","rating":1-5,"comment","correction"}` |
| `metrics.json` | `ftm decide` | §11 |
| `decision.json` | `ftm decide` | `{"accepted": bool, "reasons": [...], "champion_before", "champion_after"}` |
| `feedback.md` | `ftm decide` | Claude-readable synthesis that drives the next plan (§12) |

## 8. Data records (all JSONL data files)

```json
{"id": "syn-r001-0042", "messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}],
 "source": "real|synthetic|feedback", "meta": {"origin": "file.csv", "round": 1, "tags": ["edge-case"]}}
```
* The last message is the `assistant` target. `system` is optional; the spec's `system_prompt`
  is injected at build time when absent. Multi-turn is allowed; only assistant turns get loss.
* `ftm data add` accepts records JSONL, `{"prompt","completion"}` / `{"input","output"}` JSONL,
  CSV with `input,output` columns, or a folder of those. It normalises, validates and writes
  `data/<source>/<stem>.jsonl`. Invalid rows are reported with line numbers, never silently dropped.
* `<think>...</think>` blocks are stripped from assistant content.
* Dedup key: sha256 of normalised (lower-cased, whitespace-collapsed) concatenated user content.
* Golden protection: any training row whose user content is near a golden input is dropped at
  build time (`dropped_reason: "near_golden"`). Words are lower-cased with punctuation dropped
  (`data.words_of`, `\w+`); each golden input is compared at its own n-gram size
  (`data.near_golden_n`): word 5-grams normally, word bigrams for golden inputs of 3-4 words,
  single words for 1-2 words; near = Jaccard ≥ `NEAR_GOLDEN_JACCARD` (0.6), and the same bag of
  words in any order counts as 1.0. The dedup key above is unchanged, so frozen golden manifests
  keep their keys.
* Rejected data stays out: synthetic rows whose `meta.round` is a round whose `decision.json` says
  rejected are left out of every later build (`dropped_reason: "rejected_round"`; `data.rejected_rounds`).
  That data was the rejected change, so keeping it would turn the next round into champion +
  rejected data + new change. Real and feedback rows are never left out; nothing is deleted. Right
  after a rejected data round, `decide.suggest_next_change` skips the targeted-data rules so the
  next suggestion is a training change on the champion's data (or, failing that, data of a
  different kind).
* Golden selection (`freeze-golden`): target `defaults.GOLDEN_SIZE` (40), take up to 70% from real
  rows (stratified by file), fill with synthetic; never feedback rows. Frozen rows are removed from
  the training pool permanently.

## 9. TrainConfig (`ftm.profile.resolve_train_config(hw, history, overrides, data_stats) -> TrainConfig`)

Fields: `base_model, base_revision, method (qlora|lora), precision (fp16|bf16|fp32), seq_len,
batch_size, grad_accum, lora_r, lora_alpha, lora_dropout, learning_rate, epochs, warmup_ratio,
max_steps (-1 = epochs), seed, gradient_checkpointing, optim, device ("cuda"|"mps"|"cpu")`.

Tier table (usable VRAM = total − idle use; all values in `defaults.py`):

| usable VRAM | seq_len | batch × accum | r / alpha | fp32 logits (batch × seq × vocab × 4 B) |
|---|---|---|---|---|
| < 3.0 GB (CUDA) | first run: refuse (doctor explains); later runs: lowest tier when the measured need fits (below) | | | |
| 3.0–5 GB | 1024 | 1 × 16 | 16 / 32 | 0.6 GiB |
| 5–9 GB | 2048 | 1 × 16 | 16 / 32 | 1.2 GiB |
| 9–17 GB | 2048 | 2 × 8 | 32 / 64 | 2.3 GiB |
| ≥ 17 GB | 4096 | 2 × 8 | 64 / 128 | 4.6 GiB |
| Apple MPS (≥ `MPS_MIN_RAM_GB` = 16 GB unified memory) | 1024 | 1 × 8 | 16 / 32 | |

Effective batch is 16 on every CUDA tier. TRL 1.20's SFTTrainer scores the LM head in tiles
(`fused_lm_head`) and never builds the full logits, but the tiers are sized as if it did: fp32 logits
would take batch × seq_len × `BASE_VOCAB_SIZE` (151936) × 4 bytes, kept ≤ `MAX_LOGITS_VRAM_SHARE`
(0.3) of each tier's minimum VRAM. On Apple Silicon below 16 GB unified memory
training is refused (`LOW_UNIFIED_MEMORY`, doctor blocker of scope train, also raised by the train
job except with `--smoke`): the fp32 weights alone are ~8.1 GB.

Measured need (`profile.measured_need`): below the 3.0 GB first-run minimum a CUDA run is admitted
when an earlier clean QLoRA run (no OOM retry, no spill, not smoke) on a same-size GPU covers the
planned run - longest row (`max_row_tokens`, not just `seq_len`: there is no packing), `batch_size`,
`lora_r`, storage precision and activation checkpointing all at least as large - and that run's peak
reserved VRAM + `CUDA_CONTEXT_GB` (0.1 GB on Windows, measured; 0.4 GB elsewhere) ≤ free VRAM +
`WDDM_VRAM_SLACK_GB` (0.2 GB, Windows only: WDDM evicts part of other processes' VRAM under
pressure and spills instead of failing). The closest covering run is the evidence (the highest peak
among covering runs of that smallest size). Otherwise `LOW_VRAM` quotes the threshold that applied.
This is what lets a 4 GB card that also drives the desktop (whose compositor can hold 1.3 GB) train.

Hardware fitting from history: the headroom ratio is the previous run's need against the VRAM free
now - on CUDA `(peak_vram_mb/1024 + CUDA_CONTEXT_GB) / (usable now + WDDM slack)`, elsewhere
`peak_vram_mb / vram_total_mb`. Below 0.70 the next round may step `batch_size` up (halving
`grad_accum`); above 0.92 or after an OOM retry it halves `batch_size` (doubling `grad_accum`).
`decide`'s `rank_up` suggestion uses the same ratio against the run's own `vram_free_mb` (old
telemetry without it: peak / total). At batch 1 with peak > 0.92 and no OOM the config
is kept (a smaller `seq_len` would cut training rows) and `reasons` says so: lower `lora_r`
(`ftm plan --change lora_r=<r/2>`) or close programs using VRAM. On OOM inside a run (CUDA or MPS):
batch > 1 → halve `batch_size`; batch 1 → halve `seq_len` (min 512); `grad_accum` doubles either
way. At most `MAX_OOM_RETRIES` (2) retries, recorded as `oom_retries`; after that the job fails
with `OOM`. `seq_len` never exceeds the longest tokenised training row rounded up to a multiple
of 256 (min 512). If bf16 was chosen but the card torch sees has compute capability < 8.0, the
job trains in fp16 and warns. Overrides from `ftm plan` win last.

Doctor (`ftm doctor`, `ftm.hardware.detect`) reports, besides the above: `gpus` (each with its
nvidia-smi `index`), `gpu_index` (the chosen card, pinned by the train job, §6), `home_source` (§3)
and `nvidia_note` (e.g. `CUDA_VISIBLE_DEVICES=X hides every NVIDIA GPU`). Blockers carry a scope:
`setup` blocks `ftm setup` and everything after; `train` blocks training/export only. Platform
blockers: `NO_GPU` (scope `train` on Linux/Windows without a GPU, where `--smoke` still runs; scope
`setup` on Intel Macs, which have no PyTorch wheels), `LOW_UNIFIED_MEMORY` (train, Apple Silicon
< 16 GB), `NO_OLLAMA_CLI` (train: an Ollama server answers but there is no local `ollama` binary,
e.g. Docker or a remote server; export runs `ollama create` with GGUF files on this disk, so it
needs both on this machine; serving existing models via ask / MCP still works).

## 10. Judging

`ftm judge packet --round N [--batch-size 10]` writes `packet-K.jsonl` items:
```json
{"id": "...", "input": "...", "reference": "...", "A": "...", "B": "...",
 "checks": {"json_valid": true}, "task": "...", "preferences": "...", "rubric": [...]}
```
A and B are the candidate and champion outputs in a random (seeded) order. In round 0 there is no
champion: items carry only `A`.

The judge agent returns a JSON array, one object per item:
```json
{"id": "...", "scores_A": {"<rubric id>": 1-5}, "scores_B": {"<rubric id>": 1-5},
 "preference": "A|B|tie", "evidence": "short quote/why for any score < 5"}
```
(`scores_B` and `preference` omitted in round 0.) `ftm judge record --round N --file <path>`
validates, maps A/B back via `key.json`, and writes `judgments.jsonl`:
`{"id","candidate_scores","champion_scores","preference": "candidate|champion|tie","evidence"}`.
`evidence` keeps the judge's blind A/B wording but is prefixed with the item's mapping, e.g.
`[A=champion, B=candidate] accuracy A: ...` (`[A=candidate] ...` in round 0; idempotent).
feedback.md and the rating sample's `judge_evidence` add the same prefix from `key.json` at
display time, so rows recorded before the prefix existed read correctly too. Missing items are reported; `record` refuses to advance state until every packet item is judged
(or `--allow-partial`).

## 11. Scoring and the accept rule (`ftm.scoring`)

Per item: `judge_norm = Σ w·(score−1)/4 / Σ w` (0–1). If the user rated the item,
`item_quality = (rating−1)/4` (user overrides judge). `item_score = 0.5·check_score + 0.5·item_quality`
when the spec has checks, else `item_quality`.

`metrics.json`: `{"round", "n", "check_pass_rate", "quality", "score", "by_source": {...},
"by_rubric": {...}, "by_check": {...}, "by_criterion": {"AC-001": {"value", "threshold", "met"}},
"win_rate", "tokens_per_sec", "chosen_quant", "peak_vram_mb", "judge_user_agreement",
"eval_samples", "check_noise"}` (`check_noise` only against a champion with sampled answers on at
least one side). Check rates average each item's pass fraction over its eval answers.
`win_rate = (wins + 0.5·ties) / n` over pairwise judgments; a user rating of a candidate item
that is ≥ 4 / ≤ 2 overrides the judge's preference for that item to win / loss.

Accept a candidate when all hold (round 0 is always accepted):
1. `check_pass_rate ≥ champion.check_pass_rate − margin`, with `margin = max(0.02, 1.64 · SE)` and
   SE the sampling-noise standard error of the difference of the two rates
   (`metrics.check_noise = {"n", "se", "margin", "answers": {"candidate", "champion"}}`). Seed noise
   shows inside an item, as the same model passing one sampled answer and failing another: per item
   with K ≥ 2 answers and pass fraction p, the per-answer variance is p(1−p)K/(K−1), and the item's
   rate varies by that / K. A side answered once borrows the other side's per-item variance (equal
   if the models do not differ). Items the two models pass or fail differently on every answer are
   real change and add nothing, so churn never buys slack. With one answer per item on both sides
   there is no estimate and the margin is the flat 0.02: right for greedy decoding (no sampling
   noise), conservative for `--samples 1` at temperature > 0 (the noise is there, just unmeasured). Why: one
   unchanged model scored 25–28/40 on the demo's owners check across five seeds, so a flat 0.02
   (less than one item of 40) decided rounds on sampling luck.
2. `win_rate ≥ 0.55`, or (no pairwise data) `score ≥ champion.score + 0.03`
3. `tokens_per_sec ≥ spec.targets.min_tokens_per_sec`
4. the user did not veto the round (`ftm rate record --veto`)

Accept → champion = this round, `ollama cp` to `:latest`, registry updated, previous champion kept,
older non-champion Ollama models and their files pruned. Reject → `consecutive_rejections += 1`;
at `defaults.PLATEAU_ROUNDS` (3) → state `paused` (plateau). Free disk below
`defaults.DISK_RESERVE_GB + defaults.DISK_PAUSE_MARGIN_GB` (3 + 2 = 5 GB) → `paused` (disk;
`pause_reason` says e.g. `disk: only 4.2 GB free (need 5.0 GB); ...`). The margin leaves room
for the next round before a step would cut into the 3 GB reserve.

## 12. feedback.md (drives the next round)

Sections: Outcome · Acceptance criteria table · Failing checks clustered by check name (counts and
short paraphrased descriptions, never verbatim golden inputs; for value-count checks such as
`field_match`, the failure shape: more values than the reference = invented/over-extracted entries,
fewer = missed entries, as many = wrong values) · Lowest rubric axes with judge
evidence · User ratings and comments · MCP usage ratings since the last round · Per-source quality
(real vs synthetic; a gap > 0.15 means the synthetic data is off-distribution) · Hardware (peak
VRAM %, tokens/s, chosen quant, OOM retries) · **Suggested next change**: rule-based, exactly one
primary change (targeted data for the worst cluster, aimed at its dominant failure
shape when one shape is at least half of its failures | epochs ± 1 | learning rate × 0.5 | rank up |
batch/seq per §9 | add real/feedback rows) with a hypothesis sentence to pass to `ftm plan`.

## 13. CLI envelope

Every `ftm` command prints exactly one JSON object to stdout and exits 0 unless the CLI itself
crashed (exit 2):
```json
{"status": "ok|error|needs_action|running", "summary": "one line for Claude",
 "data": {}, "next_actions": ["ftm ..."], "artifacts": ["<paths>"],
 "error": {"code": "OOM|DISK|NO_GPU|...", "hint": "root cause + safe retry", "retryable": true}}
```
Logs go to stderr. Commands: `doctor`, `setup`, `config get|set`, `init`, `data add|freeze-golden|build|stats`,
`baseline`, `plan`, `train`, `export`, `eval`, `judge packet|record`, `rate sample|record`, `decide`,
`next`, `status`, `report`, `job status|wait|cancel|list`, `resume`, `prune`, `mcp`.

Command details beyond the state table (§5):
* `ftm init [name] --spec <path> [--force]`: an existing name fails with `EXISTS` (hint: "Use
  another name, or --force to archive it and start over."). `--force` never deletes anything: it
  refuses with `BUSY` (retryable; next `ftm job wait <id>`, `ftm job cancel <id>`) while a job of
  the project is queued or running (a dead job is recovered first), otherwise moves the folder to
  `projects/<name>.old-<UTC stamp>` (`-2`, `-3`, ... if taken), renames the archived `project.json`
  to `project.archived.json`, and creates a fresh project. The envelope adds `data.archived_to`;
  history reads `project created (previous project archived to ...)`. A failed move is
  `ARCHIVE_FAILED` (retryable; usually a file in the folder is open). The project's registry entry
  is removed (`data.unregistered_model`), so MCP `ask` never serves the archived champion under the
  new spec; its Ollama models stay installed, and the new project's exports reuse the same tags.
* `ftm plan [--hypothesis H] [--change k=v ...] [--round N]`: allowed in `decided` (plans N+1)
  and in `round_planned` / `data_built` (re-plans the current round, §5). A `precision` change is
  checked against this machine's hardware (`BAD_OVERRIDE`, e.g. bf16 on compute capability 7.5).
  Re-plan summary: `Re-planned round N. plan.json replaced; the round's data is kept, rebuild the
  training set.`
* `ftm export --reexport [--round N]`: allowed in `exported` / `evaluated` / `judged` / `rated`
  when the round's Ollama model was removed (eval/decide report `MODEL_MISSING`, eval
  `NOT_EXPORTED`). It rebuilds exactly the round's recorded `chosen_quant` (export.json) from the
  kept adapter, with no quant ladder, registers it even if today's benchmark misses the target, and
  returns to the same state with eval/judge/rating results kept. Job args:
  `{"base_only": N == 0, "reexport": true, "quants": [<chosen_quant>]}`; the job result adds
  `"reexport": true`. Errors: `NO_EXPORT_RECORD` (no `chosen_quant` and the state is past
  `exported`, or the job finds eval outputs without it; not retryable: do not re-export blindly),
  `REEXPORT_QUANT_MISMATCH` (a pinned quant differs from the recorded one), `BAD_QUANT` (more than
  one or an unknown quant), `REEXPORT_UNAVAILABLE` (retryable: the recorded quant is not Q8_0 and
  llama-quantize is missing). Without export.json and without eval outputs the normal ladder runs.
  Warnings: llama.cpp tag changed since the original export; the rebuilt quant is slower than the
  target now; it could not be benchmarked.
* `ftm prune [--dry-run]`: deletes `export_tmp` of rounds other than the current one and
  `adapter` of rounds that are neither current nor champion; returns `data.removed`,
  `data.freed_gb`, `data.dry_run`. Refuses with `BUSY` (retryable, next `ftm job wait <id>`), also
  for `--dry-run`, while any heavy job runs or the project is in a running state (a dead job is
  recovered first).
* `ftm config set home <path>` writes `~/.ftm/config.json`; it has no effect while `FTM_HOME` (the
  plugin's `home` option) is set (§3).

## 14. MCP server (`ftm mcp`, stdio)

Tools (bounded inputs, annotated, errors returned as tool errors with a recovery hint):
* `ask(prompt, project?, system?, max_tokens?)` → `{output, output_id, model, tokens_per_sec}`; appends to usage.jsonl.
* `list_models()` → projects with champion tag, round, task, key metrics.
* `model_info(project)` → spec summary, champion metrics, acceptance criteria status, intended use.
* `rate_output(output_id, rating 1-5, comment?, correction?)` → appends usage_ratings.jsonl;
  corrections become `source=feedback` rows at the next `ftm data build`.
