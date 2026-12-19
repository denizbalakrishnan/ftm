# ftm: fine-tune me

ftm has Claude fine-tune a small model of your own for one task. Claude interviews you about the
task, builds a dataset from your real examples plus synthetic ones, fine-tunes
[Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) on your own GPU, measures every version on a
frozen exam with blind judges and your spot-checks, and keeps improving it round after round.
The result runs locally in [Ollama](https://ollama.com), and Claude can call it as an MCP tool.

It is a [Claude Code](https://code.claude.com) plugin: three skills (`/ftm:start`,
`/ftm:improve`, `/ftm:status`), two agents (`ftm:judge`, `ftm:data-generator`), an MCP server, and
a Python engine that trains, exports and evaluates the models.

## Who it's for

ftm makes sense when you have one narrow, repeated task and one of these matters more than the
last bit of quality:

- Privacy. The tuned model runs on your machine through Ollama, so the text you send it at use
  time stays local. (Building the dataset does go through Claude; see
  [Privacy](#privacy-what-goes-to-claude).)
- Volume and cost. There is no per-request charge, so it suits jobs like tagging support tickets
  or pulling fields out of invoices thousands of times.
- Your own conventions. The model learns how you label things from your examples: who counts as
  the owner, what counts as urgent, what to leave out.
- Speed and offline use. On a GTX 1650 the demo model answers at about 70 tokens per second, with
  no network needed.
- Delegation. Claude can hand routine calls to your model over MCP instead of doing them itself.

It is a poor fit for tasks that need broad knowledge or multi-step reasoning, since a 1.7B model
is narrow. It is also a poor fit for tasks you do now and then, where asking Claude directly is
simpler, and for tasks where you have no examples or no way to check an answer, because the loop
needs both to measure progress.

Expect a general model such as Claude to do better on most tasks, likely including the demo task
below; that comparison was not measured. ftm pays off when privacy, cost, volume or offline use
outweigh that gap.

## Contents
- [Who it's for](#who-its-for)
- [Requirements](#requirements)
- [Install](#install)
- [Quickstart](#quickstart)
- [How the loop works](#how-the-loop-works)
- [Tested end to end](#tested-end-to-end)
- [Why Qwen3-1.7B](#why-qwen3-17b)
- [Hardware support](#hardware-support)
- [Disk budget](#disk-budget)
- [Using your model](#using-your-model)
- [Privacy: what goes to Claude](#privacy-what-goes-to-claude)
- [FAQ](#faq)
- [Uninstall](#uninstall)

## Requirements

- Claude Code 2.1.328 or newer.
- [uv](https://docs.astral.sh/uv/) on `PATH` (it runs the engine and the MCP server).
- [Ollama](https://ollama.com/download) installed and running on the same machine. Exporting a
  model needs the local `ollama` command; a Docker or remote Ollama server can only serve models
  that already exist.
- git, to fetch the GGUF converter from llama.cpp.
- A GPU: NVIDIA Turing or newer (GTX 16xx / RTX 20xx+) with driver 580+ and ≥ 3 GB free VRAM for
  the first run, or an Apple Silicon Mac with ≥ 16 GB memory. Later rounds are sized from what
  earlier runs measured, so a 4 GB card that also drives the desktop works. Intel Macs are not
  supported. See [Hardware support](#hardware-support).
- About 20 GB free disk for the first round (see [Disk budget](#disk-budget)).
- Windows 10/11, Linux, or macOS.

You do not need to install Python, PyTorch or CUDA yourself: `ftm setup` builds a dedicated
training environment for your hardware.

## Install

In Claude Code:

```
/plugin marketplace add denizbalakrishnan/ftm
/plugin install ftm@ftm-marketplace
```

When the plugin is enabled, Claude Code asks for two optional settings (change them later in
`/config`):

| Option | Default | Meaning |
|---|---|---|
| `home` | empty = `~/ftm` | Where ftm keeps the training env, models, data and rounds. On Windows keep it short, e.g. `C:\ftm` (≤ 60 characters). When set, it overrides `ftm config set home`; change it here to move the home. |
| `ollama_url` | `http://127.0.0.1:11434` | Your Ollama server. |

## Quickstart

```
/ftm:start turn my messy meeting notes into a JSON list of action items
```

Claude then:
1. checks your machine (`ftm doctor`) and installs the training stack in the background;
2. interviews you, one question at a time, into a `spec.yaml` with 3-7 measurable acceptance
   criteria, automatic checks, and a scoring rubric;
3. imports your real examples (you point it at files) and generates synthetic ones in parallel;
4. freezes a 40-item golden exam that is never trained on;
5. measures the untuned base model (round 0);
6. hands over to `/ftm:improve`, which runs the self-improvement loop.

Later: `/ftm:improve` to keep going (it resumes wherever it stopped), `/ftm:status` to see how
your models are doing and how to use them.

## How the loop works

```mermaid
flowchart TD
    A[feedback.md from last round] --> B[Claude picks ONE change<br/>data / hyperparameter / hardware]
    B --> C[ftm plan: hypothesis recorded]
    C --> D[data-generator agents write<br/>targeted synthetic rows]
    D --> E[ftm data build<br/>dedupe, drop near-golden rows]
    E --> F[ftm train<br/>QLoRA on your GPU]
    F --> G[ftm export<br/>merge, GGUF, quantize, Ollama]
    G --> H[ftm eval<br/>golden set + deterministic checks]
    H --> I[judge agents<br/>blind A/B vs champion]
    I --> J[you spot-check ~5 outputs<br/>Good / Okay / Bad / correction]
    J --> K{ftm decide}
    K -->|wins| L[new champion<br/>ftm-name:latest]
    K -->|loses| M[champion kept]
    L --> A
    M --> A
```

Each round changes exactly one thing and states a falsifiable hypothesis. A candidate replaces
the champion only if all of these hold:
- its deterministic check pass rate is no further below the champion's than sampling noise
  (1.64 standard errors, and at least 2 points);
- it wins at least 55% of blind pairwise comparisons;
- it stays above your speed target;
- you did not veto it.

The loop pauses and Claude asks you how to proceed after three rejections in a row, after the
same job fails three times in a row (for example repeated out-of-memory), or when disk runs low.

The rubric and checks never change mid-loop, the golden set only grows through a separately
locked extension (`ftm data extend-golden`), and nothing similar to a golden item is
trained on. Judges never know which output is new, and every round is compared with the
champion rather than with the previous attempt, so rounds stay comparable.

Everything lives on disk under your ftm home (`project.json`, `rounds/rNNN/`, `ledger.jsonl`), so
you can close Claude Code at any time, even during training, and resume with `/ftm:improve`. A
job killed by a reboot shows as stale; `ftm next` says so and the round can be retrained.

## Tested end to end

The whole loop was run on a Windows 11 desktop with a GTX 1650 4 GB, 16 GB RAM and Ollama
0.40.22, using the demo task in [`plugins/ftm/examples/notes2json`](plugins/ftm/examples/notes2json/spec.yaml)
(meeting notes → JSON action items). Data: 70 hand-written-style rows standing in for a user's own
notes plus 245 synthetic rows from `ftm:data-generator` agents, every label re-checked by a
reviewer agent; 40 rows (28 "real") frozen as the golden exam, extended to 100 after round 12.

| Round | Change | Owner check | Judged quality | Score | Win rate vs champion | Decision |
|---|---|---|---|---|---|---|
| r000 | untuned Qwen3-1.7B (baseline) | 30% | 0.41 | 0.636 | - | champion |
| r001 | first fine-tune, 275 rows, defaults | 62.5% | 0.81 | 0.868 | 92.5% | **accepted** |
| r002 | +60 targeted rows on owner attribution | 60% | 0.70 | 0.810 | 57.5% | rejected: checks fell below the champion's |
| r003 | learning rate halved (2e-4 → 1e-4), champion's data | 50% | 0.63 | 0.767 | 32.5% | rejected: under-trained, over-extracted |
| r004 | +80 rows teaching what is *not* an action item (ideas, tentative, declined, FYI, tool names) | 62.5% | 0.76 | 0.841 | 58.8% | **accepted** (new champion) |
| r005 | +40 finer non-commitment rows (goals, parked topics, "find an owner" asks) | 60% | 0.75 | 0.835 | 51.3% | rejected: checks below the champion's, judges split |
| r006 | +40 dense multi-person notes; first round scored over 3 sampled answers per item | 60%* | 0.76 | 0.841 | 53.8% | rejected: a tie, below the 55% win-rate bar |
| r007 | +80 synthetic rows written in the style of the user's own notes ("I'll" = me, `->` and @handle assignments, shorthand) | 65%* | 0.74 | 0.836 | 50.0% | rejected: best checks so far, but a tie with the judges; 3rd rejection in a row, so the loop paused |
| r008 | resumed; r004's exact data with each real row repeated 3× (`real_repeat=3`, real share 12% → 29%) | 62.5%* | 0.75 | 0.836 | 48.8% | rejected: real-note win rate 50%, not the ≥ 60% predicted |
| r009 | r004's data with one label rule fixed: the 38 `owner: null` items dropped from 33 synthetic rows (the user's real notes never list an unowned line as a task) | 69.2%* | 0.78 | 0.858 | 56.3% | **accepted** (new champion) |
| r010 | r009's data with 15 hedged offers ("X might do Y if time, optional") no longer labelled as tasks | 67.5%* | 0.78 | 0.857 | 48.8% | rejected: 33 of 40 notes tied; too small a change to show |
| r011 | r009's exact data and order, trained for 3 epochs instead of 2 | 73.3%* | 0.79 | 0.867 | 55.0% | **accepted** (new champion), exactly on the 55% bar |
| r012 | the same data and order, trained for 4 epochs | 65.8%* | 0.78 | 0.854 | 43.8% | rejected: worse on owners and with the judges |
| exam | no training: the exam grew from 40 to 100 notes (60 new ones, locked separately) | - | - | - | - | gate change; r011 re-checked and kept |

\* mean over 3 sampled answers per item; earlier rounds scored one answer.

- Training used QLoRA r16, seq 768 (fitted to the longest row) and batch 1 × 16: 44-114 min per
  round at 73-80 s/step, with a peak of 2.6 of 4 GB VRAM. The same GPU also drives a 3440×1440
  desktop, so only 2.6-3.1 GB was free; from round 3 on, the engine sized each run from the peak
  memory measured earlier and trained at full speed. Export is Q8_0, fully on GPU, at about 70-86
  tokens/s in Ollama.
- In round 2 the judges slightly preferred the candidate, but it regressed on a deterministic
  check, so the champion stayed and the candidate's Ollama model was removed.
- Round 3 halved the learning rate and lost to the champion on every measure. The failure
  analysis showed that most owner-check failures were extra items: ideas and tentative remarks
  turned into tasks. Round 4 added data for that case, and the judges preferred it head to head.
  `feedback.md` now reports this failure shape on its own.
- Re-scoring the r004 champion under five sampling seeds gave 25-28 of 40 owner passes, so the
  one-item drops in rounds 5-6 could have been luck. Eval now samples 3 answers per item
  (temperature > 0), and the check gate allows a drop only within 1.64 × the sampling-noise
  standard error (at least 2 points). Round 6 passed that gate and was rejected on the judges'
  win rate.
- Round 7 was the third rejection in a row, so the loop paused, and a panel of agents reviewed
  the evidence before it resumed. The engine had suggested training longer based on two noisy
  single loss values; loss signals now compare window means, and the extra epoch was not tried.
  Round 8 tested a new lever, `real_repeat` (1-5 copies of each real or feedback row; the
  minimum-rows gate counts distinct examples). It made no measurable difference: 8 wins, 9 losses
  and 23 ties against r004 (one-sided sign test p = 0.69). `feedback.md` now prints the
  win/loss/tie breakdown and the win rate on real vs synthetic notes, for reporting only; the
  accept rule is unchanged.
- Four analyst agents and a critic then compared the pool's labels with the user's real notes.
  None of the 98 real items had a null owner, but the synthetic rows had 38. Round 9 removed those
  38 items and changed nothing else: the relabelled rows kept their ids and note text, and the
  training rows stayed in r004's order, so training saw the same batches. All four thresholds
  written down before training passed: win rate 56.3% (10 wins, 5 losses, 25 ties), owners pass
  rate 69% (r004: 62.5%; on real notes 69% vs 57%), 5 over-extraction failures (r008: 7) and 4
  missed-entry failures (limit 6). The gain is modest (sign test p = 0.15). It came from fixing
  labels that contradicted the user's notes; rounds 5-7 added synthetic rows, and none of them
  beat the champion. Round 10 applied the same method to a smaller conflict (15 of 870 labels).
  The judges tied 33 of 40 notes, and it was rejected. A reboot killed its first training run at
  step 42 of 46; the engine marked the job stale and the round was retrained from the start.
- Round 11 kept r009's data and row order and added a third epoch (69 steps, 86 min). The engine
  had been counting the loss drop in epoch 2 as a sign of under-training, but that drop comes from
  seeing the same rows again, so `feedback.md` now labels it as replay and the engine no longer
  suggests an extra epoch from it. The case for a third epoch came from round 3 instead, where
  less training did worse. Owner checks rose to 73% (73% on real notes, 75% on synthetic) and the
  judges gave 11 wins, 7 losses and 22 ties (sign test p = 0.24), which is exactly the 55% bar.
  Over-extraction failures stayed at 5, the limit set before training. More training helped, but
  by a margin that 40 golden notes can barely show.
- Round 12 tried a fourth epoch on the same rows (92 steps, 114 min). Training loss kept falling
  (epoch mean 0.049, down from 0.084), but owner checks dropped to 66% and the judges gave 6 wins,
  11 losses and 23 ties. The loss on rows the model has already seen three times measures
  memorization, not skill. The thresholds written before training ruled out a fifth epoch after a
  loss, so 3 epochs stays the setting for a pool of about 350 rows.
- Between rounds 12 and 13 nothing was trained. With 40 exam notes, a change that does nothing passed about one time
  in six, and the last two acceptances were close calls. There were no real notes to add, so 60
  new stand-in notes were written the same way as the original "real" ones, by agents that never
  saw the training data or the exam. Two separate labellers agreed on every owner in all 80
  drafts. The new notes are locked in their own file (`ftm data extend-golden`), the original 40
  are byte-for-byte unchanged, and the training pool still holds the same 355 rows. Re-scored on
  the new notes, r011 beat the untuned model 52 to 1 (7 ties) and beat r009 14 to 7 (39 ties), so
  its acceptance stands. Its owner rate there is only 54%, and 40% on the terse notes, mostly
  because it adds tasks nobody committed to. Two more labellers, given only the training data's
  conventions, matched all 60 answer keys, so the new exam is harder rather than mislabelled.
  From round 13 every candidate is scored on all 100 notes under the same accept rule, and the
  engine refuses to compare two models that sat different exams (`ftm eval --champion` re-scores
  the champion first).
- In a real Claude Code session the plugin loads (3 skills, 2 agents, 4 MCP tools), the MCP `ask`
  tool answers through the champion, and `rate_output` feeds the next round's feedback.
- Linux, macOS/Apple Silicon, GPUs above 4 GB and Claude Desktop integration have not been tested
  on real hardware yet; their code paths are covered by unit tests only.

## Why Qwen3-1.7B

- In 4-bit QLoRA, a 1.7B model trains on a 4 GB laptop GPU with 1024-token examples. Bigger
  models leave no room for useful sequence lengths there.
- For its size it follows instructions well and handles structured output (JSON) and multilingual
  text, which covers most personal "do this one task well" uses.
- It is Apache-2.0 and ungated: there is no license gate to accept and no usage restriction on
  your fine-tune.
- llama.cpp and Ollama support it directly, so the exported GGUF runs fast on CPU or GPU.
- ftm trains and serves it in non-thinking mode (an empty think block), so answers come back
  direct and fast.

The base model is pinned to one revision so every round is reproducible, and so ftm can ship one
tested training stack for it.

## Hardware support

| Hardware | Status | Training setup chosen automatically |
|---|---|---|
| NVIDIA, 3-5 GB free VRAM (GTX 1650, RTX 3050 4 GB) | supported (minimum tier; developed on a GTX 1650 4 GB) | QLoRA, fp16, seq 1024, batch 1 × 16 |
| NVIDIA, 5-9 GB (RTX 2060/3060/4060) | supported | QLoRA, seq 2048, batch 1 × 16 |
| NVIDIA, 9-17 GB (RTX 3080/4070 Ti/4080) | supported | QLoRA, seq 2048, batch 2 × 8, r 32 |
| NVIDIA, ≥ 17 GB (RTX 3090/4090/5090) | supported | QLoRA, seq 4096, batch 2 × 8, r 64 |
| NVIDIA Pascal or older (GTX 10xx), < 3 GB VRAM | not supported | - |
| Apple Silicon, ≥ 16 GB | supported (slower) | LoRA, fp32 on MPS, seq 1024 |
| Apple Silicon, < 16 GB | not supported (fp32 LoRA does not fit) | - |
| Linux / Windows without a supported GPU | pipeline smoke test only | - |
| Intel Mac | not supported (no PyTorch wheels for Intel macOS) | - |

bf16 is used on Ampere and newer, fp16 below that. The engine also adapts batch size and
sequence length from each round's measured peak VRAM and recovers from out-of-memory errors.
With several NVIDIA GPUs, ftm trains on the best one (`ftm doctor` shows which); set
`CUDA_VISIBLE_DEVICES` to nvidia-smi indices before starting Claude Code to choose another.

## Disk budget

| Item | Size |
|---|---|
| Training environment (PyTorch + libraries) | ~4.5 GB, once |
| Base model download | ~4.1 GB, once |
| Temporary export files per round (merged model + bf16 GGUF) | ~7 GB, deleted after export |
| Quantized model per kept round in Ollama | 1.1-2.2 GB |
| LoRA adapter per kept round | 20-150 MB |
| Reserve ftm always leaves free | 3 GB |

The loop pauses when less than the reserve plus 2 GB (5 GB) is free after a round. Adapters are
kept for the champion and the current round; in Ollama the champion, the previous champion and
the current round stay. `ftm prune` (via `/ftm:status`) removes the rest; it waits while a job
is running.

## Using your model

- In Claude Code, the plugin's MCP server exposes `ask`, `list_models`, `model_info` and
  `rate_output`. Say "ask my notes2json model to ...". Ratings and corrections you give through
  `rate_output` become training data for the next round.
- In a terminal, run `ollama run ftm-<name>` (the `latest` tag is always the champion), or use any
  app that talks to the Ollama API.
- In Claude Desktop, `/ftm:status` shows the exact `claude_desktop_config.json` entry for your
  machine and, with your OK, adds it. Config file locations:
  - Windows: `%APPDATA%\Claude\claude_desktop_config.json` (Microsoft Store install:
    `%LOCALAPPDATA%\Packages\Claude_pzs8sxrjxfjjc\LocalCache\Roaming\Claude\claude_desktop_config.json`)
  - macOS: `~/Library/Application Support/Claude/claude_desktop_config.json`

## Privacy: what goes to Claude

ftm runs training, evaluation and serving entirely on your machine. Claude (the model behind
Claude Code) sees what it needs to drive the loop:

- your interview answers and the resulting spec;
- the real example files you point it at (it skips `.env`, keys and other secret stores);
- the synthetic data it writes;
- golden inputs, references and model outputs inside judge packets (read by judge subagents);
- the ~5 items per round shown to you for spot-checks, and `feedback.md` summaries;
- prompts and outputs when you ask Claude to use your model through the MCP `ask` tool.

Your model weights, adapters and GGUF files never leave your machine. The engine downloads the
base model from Hugging Face, Python packages from PyPI and download.pytorch.org, and the GGUF
converter from GitHub; it sends nothing else anywhere. If your data must not reach Claude at all,
ftm is not the right tool.

## FAQ

**How long does a round take?** It depends on the GPU and the data size; training dominates, and
a 4 GB card is the slowest supported tier. Each round records its measured training time in
`rounds/rNNN/telemetry.json`, and Claude tells you the previous round's duration when it starts
the next one.

**Do I have to stay at the computer?** No. Say you are away and Claude skips the spot-check;
jobs run in the background and survive closing Claude Code. Keep the PC from sleeping.

**Can I use a different base model?** Not in this version. The base is pinned so the training
stack, chat template and export path are tested end to end.

**My task changed. Can I edit the spec?** Start a new project with `/ftm:start`. Editing the spec,
rubric or golden set mid-loop would make rounds incomparable.

**It says "paused".** Three rounds in a row did not beat the champion, the same job failed
three times in a row, or less than 5 GB of disk is free. Claude will explain and ask: add real
examples or corrections, change strategy (a failing round can be re-planned), free disk, or stop.

**I removed a model with `ollama rm` and now evaluation fails.** If it was the current round's
model, Claude runs `ftm export --reexport`, which rebuilds the same quantization from the kept
adapter without losing the round's results.

**Where are the files?** Under the ftm home (`~/ftm` by default): `projects/<name>/` holds the
spec, data, rounds, ledger and usage logs.

## Uninstall

1. In Claude Code: `/plugin uninstall ftm@ftm-marketplace` (also deletes the plugin's own data
   folder with the engine's small Python env).
2. Remove models from Ollama: `ollama list`, then `ollama rm ftm-<name>:latest` (and other
   `ftm-` tags).
3. Delete the ftm home (default `~/ftm`; contains the training env, base model cache, your
   projects and data) and `~/.ftm/config.json`.

## License

MIT (see [LICENSE](LICENSE)). Qwen3-1.7B is Apache-2.0 (Alibaba Cloud / Qwen team).
See [docs/DESIGN.md](docs/DESIGN.md) for design decisions and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
for formats and contracts.
