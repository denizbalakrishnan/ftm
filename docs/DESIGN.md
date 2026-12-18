# ftm design decisions

Why ftm is built the way it is. Formats, states and CLI contracts live in
[ARCHITECTURE.md](ARCHITECTURE.md); this page explains the choices behind them.

## Goal

A user with a consumer GPU and a Claude Code subscription gets a small local model that is
measurably good at one of their tasks, without knowing anything about fine-tuning. Claude does
the expert work (interviewing, data, judging, deciding what to change); a deterministic engine
does everything that must be reproducible (state, training, export, scoring).

## Split: skills + agents + engine

- **Skills** (`/ftm:start`, `/ftm:improve`, `/ftm:status`) hold the procedure and judgement
  calls: what to ask, which change to make, how to present results.
- **Agents** do parallelisable, context-heavy work with narrow tools: `ftm:judge` (read-only,
  one packet each) and `ftm:data-generator` (writes one JSONL batch each). Parallel subagents keep
  the main conversation small and make judging fast.
- **Engine** (`ftm` CLI, Python) owns the state machine, files, jobs and all arithmetic. Every
  command returns one JSON envelope with `next_actions`, and `ftm next` always says what to do,
  so a cold session (or a different Claude) can resume without memory.

Why not let Claude run Python snippets directly: state transitions and scores must be identical
across sessions and auditable on disk; prose instructions cannot guarantee that, code can.

## Base model: Qwen3-1.7B (pinned revision)

- Fits QLoRA training on 4 GB VRAM at a useful sequence length (1024), the floor of common
  consumer GPUs; larger models do not leave enough room there.
- Apache-2.0 and ungated: nothing to accept, no restrictions on the fine-tuned output.
- Good instruction following and JSON output for its size; multilingual.
- Well supported by llama.cpp/Ollama, so the export path is the mainstream one.
- Run in **non-thinking mode** (empty think block on every answer): personal tasks need direct
  answers, and short outputs train and serve faster on small GPUs.

One fixed base lets ftm pin and test one training stack and one chat template end to end instead
of supporting a matrix of models that would each fail differently.

## Toolchain

- **Two Python environments.** The light env (`mcp`, `httpx`, `pyyaml`) runs the CLI and MCP
  server via `uv run` from the plugin, so the MCP server starts in seconds and never loads
  torch. The training venv (`<home>/train-venv`) is built by `ftm setup` for the detected
  hardware (CUDA wheels, MPS, or CPU) with pinned versions of torch, transformers, peft, trl,
  accelerate, datasets and bitsandbytes.
- **Detached jobs.** Training, export and eval run as detached worker processes with heartbeats
  and JSON job records, so they survive Claude Code tool timeouts and session restarts.
  `ftm job wait` blocks for at most ~9 minutes per call to stay under tool-call limits. A job
  that fails while nobody watches is recorded on the project (`last_job`), so `ftm next` in a
  cold session reports it instead of silently offering the same step again.
- **QLoRA NF4** on CUDA (smallest memory footprint), LoRA on Apple MPS (no 4-bit kernels there).
  fp16 below compute capability 8.0 (no bf16), bf16 above.

## Export path

Merge the adapter into the base on CPU (bf16) → `convert_hf_to_gguf.py` from the llama.cpp tag
Ollama itself vendors → bf16 GGUF → `llama-quantize` bundled with Ollama → `ollama create` with
ftm's non-thinking template and the spec's system prompt.

- Using the converter version Ollama vendors avoids tokenizer/architecture mismatches.
- Using Ollama's own quantizer avoids building llama.cpp.
- Quantization is chosen per round from a ladder (Q8_0 → Q6_K → Q5_K_M → Q4_K_M): the best
  quality that meets the user's speed target on this machine.
- **Evaluation runs through the same Ollama model** the user will use, so what is measured is
  exactly what is served (quantization and template effects included). If that model is removed
  later, `ftm export --reexport` rebuilds exactly the quant that was evaluated (no new ladder
  pick) and keeps the round's results.

## Loop and anti-Goodhart

The loop optimises numbers; the design keeps the numbers tied to what the user wants.

- **Frozen golden set** (40 items, mostly real) taken out of the training pool before round 0,
  locked by hash. Training rows similar to golden items (word-n-gram Jaccard ≥ 0.6, ignoring case,
  punctuation and word order, with shorter n-grams for short inputs) are dropped.
- **Spec, rubric and checks frozen with it.** Changing the target mid-loop would make rounds
  incomparable; a new goal means a new project.
- **One change per round with a written hypothesis**, so every result is attributable and the
  ledger reads like a lab notebook.
- **Compare against the champion**, never the previous attempt; accept only on a blind pairwise
  win rate ≥ 0.55 with no check regression and the speed target met. "Regression" means a drop
  larger than sampling noise: eval answers each golden item three times when sampling, and the
  tolerance widens from 0.02 to 1.64 standard errors of the seed noise those answers show (how
  often one model passes an item on one answer and fails it on another). Real differences between
  the models never widen it.
- **Blind, randomised judging**: per-item seeded A/B order, judges never see the key, judge
  instructions penalise length and leniency, and evidence is required for every score below 5.
- **The user outranks the judge**: their rating overrides the judge's quality for that item and
  the pairwise outcome; they can veto a round.
- **Plateau detection**: three rejections in a row pause the loop for a human decision instead
  of grinding on noise. Likewise three failures in a row of the same job in one round pause it
  (`repeated failure`) instead of retrying forever; the round can then be re-planned (its plan
  replaced, its data kept) before anything is trained. A hard cap (30 rounds) bounds the loop.

## Feedback channels

1. **Deterministic checks** on every golden item (format, schema, length, forbidden content).
2. **Judge rubric scores and pairwise preferences** on every golden item.
3. **User spot-checks** (~5 items per round, chosen where the automatic signals are weakest),
   with optional comments and corrections. They override the judge for those items and inform
   `feedback.md`, but are never trained on: spot-check items come from the frozen golden set, so
   the build drops their corrections as golden duplicates.
4. **Usage ratings** through the MCP `rate_output` tool while the model is in real use; their
   corrections become `feedback` training rows at the next build.

`feedback.md` synthesises all four after each round (failing-check clusters, weakest rubric axes
with evidence, user comments, real-vs-synthetic gap, hardware) and ends with one rule-based
suggested change, which the improve skill uses as its starting point.

## Hardware fitting

- `ftm doctor` measures usable VRAM (total minus what other programs, including Ollama, hold) and
  picks a tier: sequence length, batch × accumulation, LoRA rank. Batches stay small (effective
  batch 16 via accumulation); the tiers leave room for full fp32 logits over Qwen3's 152k
  vocabulary even though TRL scores the LM head in tiles. With several NVIDIA GPUs, the card doctor sized is the one the train job
  pins.
- Each round records peak VRAM and the VRAM free when it started; the next round compares the
  measured need (peak + CUDA context) with the VRAM free now and steps the batch up below 70% and
  down above 92% or after an OOM retry, keeping the effective batch constant. The 3 GB minimum
  applies to the first run only: later runs are admitted on what earlier runs on that GPU measured,
  so a 4 GB card that also draws a large desktop can keep training. At batch 1 it keeps the config
  and says why: shrinking the window would cut training rows, which teaches truncated answers.
- On OOM inside a run, the worker halves the batch (at batch 1 the sequence length) and doubles
  accumulation (up to two retries). Sequence length never exceeds the longest training row.
- Disk is checked before heavy steps; every step keeps a 3 GB reserve free, and `ftm decide`
  pauses the loop when less than the reserve plus a 2 GB margin (5 GB) is free, so the next round
  does not start without room. Only the champion, previous champion and current round are kept.
- Platforms that cannot train are refused up front: Apple Silicon under 16 GB (fp32 LoRA does not
  fit), Intel Macs (no PyTorch wheels), and Ollama without a local CLI (export builds models from
  local GGUF files).

## Non-goals (v0.1)

- Choosing among base models, multi-GPU, or full fine-tuning.
- Cloud training. Everything heavy runs locally.
- Tasks that need long reasoning or current world knowledge; the interview says so early.
