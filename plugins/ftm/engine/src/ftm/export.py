"""The export job (ARCHITECTURE §2, §7): adapter -> merged checkpoint -> GGUF -> quant ladder -> Ollama.

`run(ctx, paths, pp, rnd, args)` is called by `ftm.worker` for `kind=export` in the train venv:

1. disk preflight (worst-case peak of the steps below + DISK_RESERVE_GB), Ollama up, base model present;
2. llama.cpp converter for the tag the installed Ollama vendors (`ftm.setup_env.ensure_converter`);
3. merge base (bf16, CPU) + LoRA adapter into `<round>/export_tmp/merged` (round 0 / `base_only`:
   a staging dir of hardlinks to the base snapshot); tokenizer files are copied from the base
   snapshot and `chat_template.jinja` = GGUF_CHAT_TEMPLATE is added, so the GGUF's embedded template
   (which Ollama >= 0.40 uses instead of the Modelfile TEMPLATE) is the ftm non-thinking one;
4. `convert_hf_to_gguf.py --outtype bf16` with the train-venv python; the merged dir is deleted;
5. quant ladder, one quant at a time to bound disk use: llama-quantize -> Modelfile
   (`ftm.chatml.modelfile_text`) -> `ollama create` a temp name -> bench -> keep or `ollama rm`.
   The FIRST (highest-precision) quant that meets `targets.min_tokens_per_sec` and is fully on the GPU
   wins (CPU-only machines: speed only); if none does, the fastest is kept and flagged. Without a
   quantizer the converter writes Q8_0 directly. The winner is copied to `pp.ollama_model(rnd)`.
   `reexport` (a missing round model, results kept) skips the ladder and rebuilds exactly the recorded
   `chosen_quant`, keeping export.json's benchmark fields (`reexport_quant`);
6. the bf16 GGUF and export_tmp are deleted (also on failure, with the temp Ollama models);
   `export.json` is written.

torch / transformers / peft are imported inside `merge_adapter` only, so the light env can import
this module and unit-test the pure helpers.
"""

from __future__ import annotations

import gc
import inspect
import os
import shutil
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from . import chatml, defaults
from .paths import Paths, ProjectPaths, round_name
from .project import Project
from .train import TRAIN_CHAT_TEMPLATE
from .util import FtmError, gb, now_iso, read_json, write_json

TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
                   "special_tokens_map.json", "added_tokens.json", "generation_config.json")
WEIGHT_FILES = ("config.json", "model.safetensors.index.json")  # plus every *.safetensors shard
RETRYABLE_BENCH = ("OLLAMA_ERROR", "OLLAMA_TIMEOUT")
# Ollama >= 0.40 renders a GGUF's embedded Jinja chat template (`template_source: gguf_chat_template`)
# and ignores the Modelfile TEMPLATE; Qwen3's own template then thinks unless the client sends
# think=false. So the GGUF gets the ftm template: chatml.render_prompt, always non-thinking (= the
# training template without its loss markers). The Modelfile TEMPLATE renders the same text for
# Ollama builds that use Go templates (e.g. OLLAMA_GO_TEMPLATE=1).
GGUF_CHAT_TEMPLATE = TRAIN_CHAT_TEMPLATE.replace("{%- generation %}", "").replace("{%- endgeneration %}", "")


class Ctx(Protocol):
    def progress(self, step: float, total: float | None = None, message: str = "") -> None: ...
    def log(self, msg: str) -> None: ...


# ---- pure helpers -------------------------------------------------------------------------------
def quant_bytes(base_bf16_bytes: int, quant: str) -> int:
    """Estimated GGUF size for `quant` given the bf16 checkpoint size."""
    bpw = defaults.QUANT_BITS_PER_WEIGHT.get(quant.upper())
    if bpw is None:
        raise FtmError("BAD_QUANT", f"Unknown quant type {quant!r}",
                       hint=f"Use one of {sorted(defaults.QUANT_BITS_PER_WEIGHT)} (defaults.QUANT_LADDER).")
    return int(base_bf16_bytes * bpw / 16.0)


def disk_plan(base_bf16_bytes: int, base_only: bool, ladder: list[str], has_quantizer: bool) -> dict[str, Any]:
    """Worst-case extra disk use of an export, by phase (bytes). Ollama's blob store is assumed to be on
    the same drive (conservative). The quant phase holds: bf16 GGUF + the current quant file + its
    Ollama blob + the best-so-far candidate's blob kept for the 'fastest' fallback."""
    merged = 0 if base_only else base_bf16_bytes
    if not has_quantizer:
        q = quant_bytes(base_bf16_bytes, defaults.QUANT_FALLBACK)
        phases = {"convert": merged + q, "create": q + q}  # merged is deleted before `ollama create`
    else:
        sizes = [quant_bytes(base_bf16_bytes, q) for q in ladder]
        worst = max((2 * s + max(sizes[:i], default=0) for i, s in enumerate(sizes)), default=0)
        phases = {"convert": merged + base_bf16_bytes, "quantize": base_bf16_bytes + worst}
    peak = max(phases.values())
    return {"phases": phases, "peak_bytes": peak,
            "need_bytes": peak + int(defaults.DISK_RESERVE_GB * 1024**3)}


def check_disk(free_bytes: int, plan: dict[str, Any]) -> None:
    if free_bytes < plan["need_bytes"]:
        raise FtmError(
            "DISK", f"Export needs about {gb(plan['need_bytes'])} GB free ({gb(plan['peak_bytes'])} GB working "
                    f"space + {defaults.DISK_RESERVE_GB:.0f} GB reserve) but only {gb(free_bytes)} GB is free.",
            hint="Free space on the ftm home drive: `ftm prune` removes old adapters/exports, `ollama rm` old "
                 "models; then retry the export (nothing was changed).", retryable=True,
            next_actions=["ftm prune"])


def qualifies(cand: dict[str, Any], min_tps: float, require_gpu: bool) -> bool:
    if cand.get("error"):
        return False
    if float(cand.get("tokens_per_sec") or 0.0) < min_tps:
        return False
    return bool(cand.get("fully_on_gpu")) or not require_gpu


def walk_ladder(ladder: list[str], evaluate: Callable[[str], dict[str, Any]],
                discard: Callable[[dict[str, Any]], None], min_tps: float, require_gpu: bool,
                bench_all: bool = False) -> tuple[list[dict[str, Any]], dict[str, Any] | None, bool]:
    """Try quants best-first; returns (candidates, chosen, met_target).

    The first qualifying quant wins. Until then the fastest candidate so far is kept (others are
    discarded at once) so it can be chosen, flagged, when nothing qualifies. `bench_all` keeps
    measuring the rest of the ladder (diagnostics) but never changes the choice.
    """
    candidates: list[dict[str, Any]] = []
    chosen: dict[str, Any] | None = None
    best: dict[str, Any] | None = None
    for quant in ladder:
        cand = evaluate(quant)
        candidates.append(cand)
        if chosen is not None:
            discard(cand)
            continue
        if qualifies(cand, min_tps, require_gpu):
            chosen = cand
            if best is not None:
                discard(best)
                best = None
            if not bench_all:
                break
            continue
        if not cand.get("error") and (best is None or cand["tokens_per_sec"] > best["tokens_per_sec"]):
            if best is not None:
                discard(best)
            best = cand
        else:
            discard(cand)
    if chosen is not None:
        return candidates, chosen, True
    return candidates, best, False


def reexport_quant(prev: dict[str, Any] | None, quants: list[str] | None, rnd: int, measured: bool) -> str | None:
    """The one quant `ftm export --reexport` must rebuild (§1: what was measured is what is served).

    It is the round's recorded `chosen_quant` (export.json); `quants` may pin it but never change it.
    None = no record and nothing measured yet (no eval outputs), so the normal ladder may run.
    """
    recorded = str((prev or {}).get("chosen_quant") or "").upper() or None
    pinned = list(dict.fromkeys(str(q).upper() for q in (quants or [])))
    if len(pinned) > 1:
        raise FtmError("BAD_QUANT", f"A re-export rebuilds exactly one quant, got {pinned}",
                       hint="Pass at most one quant (the round's recorded chosen_quant).")
    if recorded and pinned and pinned[0] != recorded:
        raise FtmError("REEXPORT_QUANT_MISMATCH",
                       f"Round {rnd} was exported and measured as {recorded}; a re-export cannot switch to {pinned[0]}",
                       hint="Re-export without a quant pin: it rebuilds the recorded quant.")
    quant = recorded or (pinned[0] if pinned else None)
    if quant is None and measured:
        raise FtmError("NO_EXPORT_RECORD",
                       f"Round {rnd} has eval results but no export.json chosen_quant, so the measured quant is unknown",
                       hint=f"Restore {round_name(rnd)}/export.json (it records chosen_quant), then retry "
                            "`ftm export --reexport`; a fresh ladder could serve a quant that was never evaluated.")
    if quant is not None:
        quant_bytes(1, quant)  # BAD_QUANT for an unknown type
    return quant


def temp_model_name(final: str, quant: str) -> str:
    return f"{final}-tmp-{quant.lower()}"


def snapshot_dir(paths: Paths, model: str, revision: str) -> Path:
    return paths.hf_home / "hub" / ("models--" + model.replace("/", "--")) / "snapshots" / revision


def safetensors_bytes(model_dir: Path) -> int:
    return sum(p.stat().st_size for p in Path(model_dir).glob("*.safetensors"))


def converter_command(python: Path | str, conv_dir: Path, src: Path, out: Path, outtype: str) -> list[str]:
    return [str(python), str(conv_dir / "convert_hf_to_gguf.py"), str(src), "--outtype", outtype,
            "--outfile", str(out)]


def converter_env(conv_dir: Path, base: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ if base is None else base)
    gguf_py = str(conv_dir / "gguf-py")
    env["PYTHONPATH"] = gguf_py + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.update(PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    return env


def quantize_command(quantizer: Path | str, src: Path, out: Path, quant: str) -> list[str]:
    return [str(quantizer), str(src), str(out), quant]


def write_modelfile(directory: Path, gguf_name: str, spec: Any, suffix: str = "") -> Path:
    path = Path(directory) / f"Modelfile{suffix}"
    path.write_text(chatml.modelfile_text(gguf_name, spec), encoding="utf-8", newline="\n")
    return path


def copy_tokenizer_files(src: Path, dst: Path) -> list[str]:
    """Copy the base snapshot's tokenizer files verbatim (never re-saved through transformers)."""
    copied = []
    for name in TOKENIZER_FILES:
        if (src / name).is_file():
            shutil.copyfile(src / name, dst / name)  # follows HF cache symlinks
            copied.append(name)
    if "tokenizer.json" not in copied and "vocab.json" not in copied:
        raise FtmError("NO_TOKENIZER", f"The base snapshot {src} has no tokenizer files",
                       hint="The base model download is incomplete; re-run `ftm setup`.")
    return copied


def write_chat_template(model_dir: Path) -> Path:
    """Make the converter embed GGUF_CHAT_TEMPLATE (it prefers chat_template.jinja over tokenizer_config)."""
    for stale in ("chat_template.json", "additional_chat_templates"):
        if (model_dir / stale).is_dir():
            shutil.rmtree(model_dir / stale)
        elif (model_dir / stale).exists():
            (model_dir / stale).unlink()
    path = model_dir / "chat_template.jinja"
    path.write_text(GGUF_CHAT_TEMPLATE, encoding="utf-8", newline="\n")
    return path


def link_or_copy(src: Path, dst: Path) -> bool:
    """Hardlink (no extra disk) when possible, else copy. Returns True when linked.
    Callers must never write to the result: a link shares bytes with the HF cache."""
    try:
        os.link(Path(src).resolve(), dst)
        return True
    except OSError:
        shutil.copyfile(src, dst)
        return False


def stage_base(base_dir: Path, stage: Path, free_bytes: Callable[[], int]) -> dict[str, Any]:
    """Round 0: a convertible view of the base snapshot (weights hardlinked, tokenizer copied,
    ftm chat template added) so the HF cache itself is never modified."""
    stage.mkdir(parents=True, exist_ok=True)
    weights = [p for p in sorted(base_dir.glob("*.safetensors"))] + \
              [base_dir / n for n in WEIGHT_FILES if (base_dir / n).is_file()]
    copied_bytes = 0
    for p in weights:
        target = stage / p.name
        if not link_or_copy(p, target):
            copied_bytes += target.stat().st_size
            if free_bytes() < defaults.DISK_RESERVE_GB * 1024**3:
                raise FtmError("DISK", "Hardlinks are not supported here and copying the base model filled the disk",
                               hint="Free space on the ftm home drive (`ftm prune`) and retry.", retryable=True)
    copy_tokenizer_files(base_dir, stage)
    write_chat_template(stage)
    return {"staged_copied_bytes": copied_bytes}


def min_tokens_per_sec(spec: Any) -> float:
    targets = getattr(spec, "targets", None) or {}
    v = targets.get("min_tokens_per_sec") if isinstance(targets, dict) else None
    return float(defaults.MIN_TOKENS_PER_SEC if v is None else v)


def _rmtree(path: Path) -> None:
    if Path(path).exists():
        shutil.rmtree(path, ignore_errors=True)


def _unlink(path: Path) -> None:
    try:
        Path(path).unlink()
    except FileNotFoundError:
        pass


# ---- heavy steps (train venv / subprocesses) --------------------------------------------------------
def merge_adapter(base_dir: Path, adapter_dir: Path, out_dir: Path, log: Callable[[str], None]) -> dict[str, Any]:
    """Base (bf16, CPU) + LoRA adapter -> merge_and_unload -> safetensors shards + base tokenizer files."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    t0 = time.monotonic()
    model = AutoModelForCausalLM.from_pretrained(str(base_dir), dtype=torch.bfloat16, device_map="cpu",
                                                 use_kernels=False)
    model = PeftModel.from_pretrained(model, str(adapter_dir))
    model = model.merge_and_unload()
    out_dir.mkdir(parents=True, exist_ok=True)
    save_kwargs: dict[str, Any] = {"max_shard_size": defaults.MERGE_SHARD_SIZE}
    if "safe_serialization" in inspect.signature(model.save_pretrained).parameters:
        save_kwargs["safe_serialization"] = True  # transformers < 5; 5.x always writes safetensors
    model.save_pretrained(str(out_dir), **save_kwargs)
    del model
    gc.collect()
    copied = copy_tokenizer_files(base_dir, out_dir)
    leftover = [p.name for p in out_dir.glob("adapter_*")]
    if leftover or not list(out_dir.glob("*.safetensors")):
        raise FtmError("MERGE_FAILED", f"The merged checkpoint in {out_dir} is not a plain model ({leftover})",
                       hint="peft did not merge the adapter; report this with the job log.")
    secs = round(time.monotonic() - t0, 1)
    log(f"merged adapter in {secs}s -> {out_dir} ({gb(safetensors_bytes(out_dir))} GB; tokenizer: {copied})")
    return {"merge_seconds": secs, "merged_bytes": safetensors_bytes(out_dir)}


def _run_tool(ctx: Ctx, argv: list[str], step: int, total: int, label: str, code: str, hint: str,
              env: dict[str, str] | None = None, cwd: Path | None = None) -> str:
    from .setup_env import run_streaming
    rc, out = run_streaming(argv, ctx, step, total, label, env=env, cwd=cwd)
    if rc != 0:
        tail = "\n".join(out.splitlines()[-15:])
        raise FtmError(code, f"{label} failed (exit {rc}):\n{tail[-1500:]}", hint=hint, retryable=True)
    return out


# ---- the job --------------------------------------------------------------------------------------
def run(ctx: Ctx, paths: Paths, pp: ProjectPaths, rnd: int, args: dict[str, Any] | None = None,
        client: Any = None) -> dict[str, Any]:
    """Export round `rnd` to Ollama as `pp.ollama_model(rnd)`; writes export.json. Returns the job result."""
    from . import ollama
    from .hardware import is_apple_silicon, query_nvidia
    from .setup_env import ensure_converter
    from .spec import load_spec

    args = dict(args or {})
    rnd = int(rnd)
    base_only = bool(args.get("base_only")) or rnd == 0
    bench_all = bool(args.get("bench_all"))
    project = Project.load(pp)
    spec = load_spec(pp.spec)
    round_dir = pp.round_dir(rnd)
    adapter_dir = round_dir / "adapter"
    tmp = round_dir / "export_tmp"
    final = pp.ollama_model(rnd)
    min_tps = min_tokens_per_sec(spec)
    t_start = time.monotonic()
    warnings: list[str] = []

    # ---- 1. preflight -------------------------------------------------------------------------
    base_dir = snapshot_dir(paths, project.base_model, project.base_revision)
    if not (base_dir / "config.json").is_file() or not safetensors_bytes(base_dir):
        raise FtmError("NO_BASE_MODEL", f"Base model {project.base_model}@{project.base_revision[:8]} is not "
                                        f"downloaded ({base_dir})",
                       hint="Run `ftm setup` (it resumes the download), then retry the export.",
                       next_actions=["ftm setup"])
    if not base_only and not (adapter_dir / "adapter_config.json").is_file():
        raise FtmError("NO_ADAPTER", f"Round {rnd} has no trained adapter at {adapter_dir}",
                       hint=f"Train the round first: `ftm train --round {rnd}`.",
                       next_actions=[f"ftm train --round {rnd}"])
    client = client or ollama.OllamaClient()
    try:
        ollama_version = client.version()
    except FtmError as e:
        raise FtmError("OLLAMA_DOWN", f"Ollama is not answering at {client.url}: {e.message}",
                       hint="Start Ollama (open the app or run `ollama serve`), then retry the export.",
                       retryable=True) from e
    exe = ollama.find_ollama_exe()
    if exe is None:
        raise FtmError("NO_OLLAMA", "The `ollama` command was not found (needed for `ollama create`).",
                       hint="Install Ollama from https://ollama.com/download, then retry.")
    quantizer = ollama.find_quantizer()
    if quantizer is None:
        warnings.append("Ollama's llama-quantize was not found: exporting Q8_0 only (no smaller quants).")
    reexport = bool(args.get("reexport"))
    prev = read_json(round_dir / "export.json") if reexport else None
    pinned = reexport_quant(prev if isinstance(prev, dict) else None, args.get("quants"), rnd,
                            (round_dir / "eval" / "outputs.jsonl").exists()) if reexport else None
    if pinned is not None:
        # re-export: rebuild exactly the recorded quant, no ladder (it could pick another one)
        if not quantizer and pinned != defaults.QUANT_FALLBACK:
            raise FtmError("REEXPORT_UNAVAILABLE",
                           f"Round {rnd} was exported as {pinned}, which needs Ollama's llama-quantize (not found)",
                           hint="Install or update Ollama so llama-quantize is available (`ftm doctor`), then retry "
                                "`ftm export --reexport`.", retryable=True)
        ladder = [pinned]
    else:
        ladder = [q.upper() for q in (args.get("quants") or defaults.QUANT_LADDER)] if quantizer \
            else [defaults.QUANT_FALLBACK]
    base_bytes = safetensors_bytes(base_dir)
    # Leftovers of an interrupted export (`ftm job cancel` kills the process tree, so no `finally` ran):
    # the temp dir and every temp Ollama model (each holds a multi-GB blob in Ollama's store).
    _rmtree(tmp)
    for q in dict.fromkeys([*defaults.QUANT_LADDER, *ladder, defaults.QUANT_FALLBACK]):
        try:
            if client.delete(temp_model_name(final, q)):
                ctx.log(f"removed stale temp model {temp_model_name(final, q)}")
        except FtmError as e:
            ctx.log(f"could not remove stale temp model {temp_model_name(final, q)}: {e.message}")
    plan = disk_plan(base_bytes, base_only, ladder, quantizer is not None)
    free_before = shutil.disk_usage(round_dir if round_dir.exists() else pp.root).free
    check_disk(free_before, plan)
    gpus, _ = query_nvidia()
    require_gpu = bool(gpus) or is_apple_silicon()
    total = 4 + len(ladder)
    ctx.progress(1, total, f"preflight ok: {gb(free_before)} GB free, need {gb(plan['need_bytes'])} GB; "
                           f"Ollama {ollama_version}, ladder {ladder}")

    created: set[str] = set()
    timings: dict[str, float] = {}
    gguf_bf16_bytes: int | None = None
    tag = ""
    candidates: list[dict[str, Any]] = []
    chosen: dict[str, Any] | None = None
    met = False
    try:
        # ---- 2. converter -------------------------------------------------------------------
        tag = str(args.get("llama_cpp_tag") or ollama.llama_cpp_tag(ollama_version, paths))
        conv_dir = ensure_converter(paths, tag, log=ctx.log)
        ctx.progress(2, total, f"converter llama.cpp {tag} ready")
        train_python = paths.train_python if paths.train_python.exists() else Path(sys.executable)
        tmp.mkdir(parents=True, exist_ok=True)

        # ---- 3. merge -------------------------------------------------------------------------
        if base_only:
            src = tmp / "base"
            timings.update(stage_base(base_dir, src, lambda: shutil.disk_usage(tmp).free))
            ctx.progress(3, total, "round 0: staged the untuned base model (no merge)")
        else:
            ctx.progress(2, total, "merging the adapter into the bf16 base on CPU")
            src = tmp / "merged"
            timings.update(merge_adapter(base_dir, adapter_dir, src, ctx.log))
            write_chat_template(src)
            ctx.progress(3, total, "adapter merged")

        def convert(outtype: str, out: Path) -> None:
            t0 = time.monotonic()
            _run_tool(ctx, converter_command(train_python, conv_dir, src, out, outtype), 3, total,
                      f"convert_hf_to_gguf --outtype {outtype}", "CONVERT_FAILED",
                      "The llama.cpp converter failed; the job log has its output. Usually low RAM/disk or a "
                      "converter/transformers mismatch - rerun `ftm setup`, then retry.",
                      env=converter_env(conv_dir), cwd=conv_dir)
            timings[f"convert_{outtype}_seconds"] = round(time.monotonic() - t0, 1)
            if not out.is_file():
                raise FtmError("CONVERT_FAILED", f"The converter exited 0 but wrote no {out.name}",
                               hint="Check the job log for converter warnings; report it if it repeats.")

        # ---- 4. convert to bf16 GGUF (quantizer) ------------------------------------------------
        bf16 = tmp / "model-bf16.gguf"
        if quantizer:
            convert("bf16", bf16)
            gguf_bf16_bytes = bf16.stat().st_size
            _rmtree(src)  # merged checkpoint or hardlinked staging dir
            ctx.progress(4, total, f"bf16 GGUF written ({gb(gguf_bf16_bytes)} GB)")

        # ---- 5. quant ladder ------------------------------------------------------------------
        def evaluate(quant: str) -> dict[str, Any]:
            i = 5 + ladder.index(quant)
            gguf = tmp / f"model-{quant}.gguf"
            t0 = time.monotonic()
            if quantizer:
                ctx.progress(i - 1, total, f"{quant}: quantizing")
                _run_tool(ctx, quantize_command(quantizer, bf16, gguf, quant), i - 1, total,
                          f"llama-quantize {quant}", "QUANTIZE_FAILED",
                          "llama-quantize failed (see the job log); usually disk space or an outdated Ollama.")
            else:
                ctx.progress(i - 1, total, f"{quant}: converting directly (no quantizer)")
                convert(quant.lower(), gguf)
                _rmtree(src)
            size = gguf.stat().st_size
            modelfile = write_modelfile(tmp, gguf.name, spec, suffix=f"-{quant}")
            name = temp_model_name(final, quant)
            ctx.progress(i - 1, total, f"{quant}: ollama create ({gb(size)} GB)")
            client.delete(name)  # stale temp from an interrupted run
            created.add(name)
            client.create_model(name, modelfile, exe=exe)
            _unlink(gguf)  # Ollama now holds its own copy
            ctx.progress(i - 1, total, f"{quant}: benchmarking")
            cand: dict[str, Any] = {"quant": quant, "bytes": size, "model": name}
            try:
                cand.update(client.bench(name))
            except FtmError as e:
                if e.code not in RETRYABLE_BENCH:
                    raise
                cand.update(tokens_per_sec=0.0, fully_on_gpu=False, size_vram=0, error=e.message)
                ctx.log(f"{quant}: bench failed: {e.message}")
            finally:
                try:
                    client.unload(name)
                except FtmError:
                    pass
            cand["seconds"] = round(time.monotonic() - t0, 1)
            ctx.log(f"{quant}: {gb(size)} GB, {cand.get('tokens_per_sec')} tok/s, size_vram "
                    f"{gb(cand.get('size_vram') or 0)} GB, fully_on_gpu={cand.get('fully_on_gpu')}")
            ctx.progress(i, total, f"{quant}: {cand.get('tokens_per_sec')} tok/s")
            return cand

        def discard(cand: dict[str, Any]) -> None:
            client.delete(cand["model"])
            created.discard(cand["model"])

        if pinned is not None:
            # re-export: the recorded quant is kept whatever the bench says now (it is what was measured)
            cand = evaluate(pinned)
            candidates, chosen, met = [cand], cand, qualifies(cand, min_tps, require_gpu)
            if cand.get("error"):
                warnings.append(f"The rebuilt {pinned} could not be benchmarked now ({cand['error']}); "
                                "it is registered anyway because it is the quant this round was evaluated with.")
        else:
            candidates, chosen, met = walk_ladder(ladder, evaluate, discard, min_tps, require_gpu, bench_all)
        if chosen is None:
            errors = "; ".join(f"{c['quant']}: {c.get('error')}" for c in candidates)
            raise FtmError("BENCH_FAILED", f"No quant could be benchmarked through Ollama ({errors})",
                           hint="Ollama could not run the model (often memory: close other GPU/RAM-heavy "
                                "programs, `ollama ps`), then retry the export.", retryable=True)
        if not met and pinned is None:
            why = "fully on the GPU" if require_gpu else ""
            warnings.append(f"No quant reached {min_tps} tok/s{' ' + why if why else ''}; kept the fastest "
                            f"({chosen['quant']}, {chosen['tokens_per_sec']} tok/s).")
        client.copy(chosen["model"], final)
        client.delete(chosen["model"])
        created.discard(chosen["model"])
    finally:
        for name in list(created):
            try:
                client.delete(name)
            except FtmError as e:
                ctx.log(f"could not remove temp model {name}: {e.message}")
        _rmtree(tmp)

    assert chosen is not None  # walk_ladder returned a candidate or BENCH_FAILED was raised
    free_after = shutil.disk_usage(round_dir).free
    record = {
        "round": rnd,
        "base_only": base_only,
        "gguf_bf16_bytes": gguf_bf16_bytes,
        "candidates": [{k: v for k, v in c.items() if k != "model"} for c in candidates],
        "chosen_quant": chosen["quant"],
        "ollama_model": final,
        "llama_cpp_tag": tag,
        "ollama_version": ollama_version,
        "met_target": met,
        "min_tokens_per_sec": min_tps,
        "require_gpu": require_gpu,
        "tokens_per_sec": chosen.get("tokens_per_sec"),
        "fully_on_gpu": chosen.get("fully_on_gpu"),
        "quantizer": str(quantizer) if quantizer else None,
        "disk": {"free_before_gb": gb(free_before), "free_after_gb": gb(free_after),
                 "planned_peak_gb": gb(plan["peak_bytes"])},
        "timings": {**timings, "total_seconds": round(time.monotonic() - t_start, 1)},
        "warnings": warnings,
        "created": now_iso(),
    }
    if reexport:
        record["reexported"] = now_iso()
        record["reexport_bench"] = {k: chosen.get(k) for k in ("tokens_per_sec", "fully_on_gpu", "error")}
    if reexport and isinstance(prev, dict) and str(prev.get("chosen_quant") or "").upper() == chosen["quant"]:
        # same quant rebuilt: the benchmark the round was measured and decided with stays the record
        for k in ("candidates", "met_target", "min_tokens_per_sec", "require_gpu", "tokens_per_sec",
                  "fully_on_gpu", "created"):
            if k in prev:
                record[k] = prev[k]
        if prev.get("llama_cpp_tag") and prev["llama_cpp_tag"] != tag:
            warnings.append(f"Rebuilt with llama.cpp {tag} (the round was exported with {prev['llama_cpp_tag']}); "
                            "the GGUF may differ slightly from the evaluated one.")
        if not met:
            warnings.append(f"The rebuilt {chosen['quant']} measured {chosen.get('tokens_per_sec')} tok/s "
                            f"(fully_on_gpu={chosen.get('fully_on_gpu')}) now; the round's recorded benchmark is kept. "
                            "Close other GPU programs if serving feels slow.")
    write_json(round_dir / "export.json", record)
    ctx.progress(total, total, f"exported {final} ({chosen['quant']}, {chosen.get('tokens_per_sec')} tok/s)")
    summary = {k: record[k] for k in ("round", "ollama_model", "chosen_quant", "tokens_per_sec", "fully_on_gpu",
                                      "met_target", "llama_cpp_tag", "warnings")}
    return {**summary, "candidates": record["candidates"], "artifacts": [str(round_dir / "export.json")],
            "round_name": round_name(rnd), "reexport": reexport}
