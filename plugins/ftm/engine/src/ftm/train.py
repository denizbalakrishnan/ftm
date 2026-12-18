"""The train job (ARCHITECTURE §2, §7, §9): QLoRA/LoRA SFT of one round, run inside the train venv.

`run(ctx, paths, pp, round, args)` is called by `ftm.worker` for `kind=train`. It reads the
round's `train.jsonl`, resolves a TrainConfig (`ftm.profile`), trains a LoRA adapter with TRL and
writes `train_config.json`, `adapter/` and `telemetry.json` into `rounds/rNNN/`.

torch / transformers / peft / trl / datasets are imported inside functions only, so the light
env can import this module (and its pure helpers are unit-testable there).

Loss masking: training text is rendered with `TRAIN_CHAT_TEMPLATE`, a `{% generation %}`-marked
copy of `ftm.chatml` (the renderer that also defines the Ollama TEMPLATE). Every row is checked to
render exactly like `chatml.render_prompt(messages, add_generation_prompt=False)`; loss falls on
each assistant turn's content + `<|im_end|>`, never on the `<think>\\n\\n</think>\\n\\n` prefix,
which the serving template pre-fills. (TRL's bundled qwen3 training template is NOT used: it puts
the think prefix inside the loss and adds think blocks to earlier assistant turns.)
"""

from __future__ import annotations

import dataclasses
import gc
import importlib.util
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Protocol

from . import chatml, defaults
from .paths import Paths, ProjectPaths, round_name
from .project import Project
from .util import FtmError, now_iso, read_json, read_jsonl, write_json

# Same text as chatml.render_prompt(..., add_generation_prompt=False), with loss markers.
TRAIN_CHAT_TEMPLATE = (
    "{%- for message in messages %}"
    "{%- if message.role == 'assistant' %}"
    "{{- '<|im_start|>assistant\\n' }}"
    "{%- if loop.last %}{{- '<think>\\n\\n</think>\\n\\n' }}{%- endif %}"
    "{%- generation %}"
    "{{- (message.content.lstrip('\\n') if loop.last else message.content) + '<|im_end|>' }}"
    "{%- endgeneration %}"
    "{{- '\\n' }}"
    "{%- else %}"
    "{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}"
    "{%- endif %}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n' }}{%- endif %}"
)

PRECISION_DTYPE = {"fp16": "float16", "bf16": "bfloat16", "fp32": "float32"}
ROLES = ("system", "user", "assistant")


class Ctx(Protocol):
    """What the worker passes in (ftm.jobs.JobContext)."""

    def progress(self, step: float, total: float | None = None, message: str = "") -> None: ...

    def log(self, msg: str) -> None: ...


# ==== pure logic (no torch) ==========================================================================
def merge_overrides(project_overrides: dict[str, Any] | None, plan_changes: dict[str, Any] | None,
                    args: dict[str, Any] | None) -> dict[str, Any]:
    """project.overrides < plan.json changes < job args (`max_steps` only)."""
    merged = {**(project_overrides or {}), **(plan_changes or {})}
    merged.pop("smoke", None)  # a job flag, not a TrainConfig field
    if args and args.get("max_steps") is not None:
        merged["max_steps"] = int(args["max_steps"])
    return merged


def cfg_dict(cfg: Any) -> dict[str, Any]:
    """TrainConfig (dataclass) or mapping -> plain dict."""
    if dataclasses.is_dataclass(cfg) and not isinstance(cfg, type):
        return dataclasses.asdict(cfg)
    if isinstance(cfg, dict):
        return dict(cfg)
    return dict(vars(cfg))


def compute_dtype_for(precision: str, fp16_tflops: float | None, fp32_tflops: float | None) -> str:
    """bitsandbytes compute dtype: the precision's own dtype, except fp16 on GPUs whose fp16 GEMM is
    much slower than fp32 (GTX 16xx) -> float32 (fp16 weights kept, AMP off)."""
    own = PRECISION_DTYPE[precision]
    if precision == "fp16" and fp16_tflops and fp32_tflops and fp32_tflops >= defaults.FP16_SLOW_RATIO * fp16_tflops:
        return "float32"
    return own


def precision_flags(precision: str, compute_dtype: str | None = None) -> dict[str, bool]:
    """fp16/bf16 (AMP) flags for SFTConfig, always both explicit (TRL defaults bf16=True otherwise).
    AMP is on only when the compute dtype is the half dtype itself."""
    if precision not in PRECISION_DTYPE:
        raise FtmError("BAD_CONFIG", f"Unknown precision {precision!r}",
                       hint=f"Use one of {sorted(PRECISION_DTYPE)} (set by ftm.profile).")
    amp = (compute_dtype or PRECISION_DTYPE[precision]) == PRECISION_DTYPE[precision]
    return {"fp16": amp and precision == "fp16", "bf16": amp and precision == "bf16"}


def sft_kwargs(cfg: dict[str, Any], output_dir: str) -> dict[str, Any]:
    """Map a resolved TrainConfig dict to `trl.SFTConfig(**kwargs)` (TRL 1.20 / transformers 5.27)."""
    max_steps = int(cfg.get("max_steps", -1) or -1)
    return {
        "output_dir": output_dir,
        "num_train_epochs": float(cfg["epochs"]),
        "max_steps": max_steps if max_steps > 0 else -1,
        "per_device_train_batch_size": int(cfg["batch_size"]),
        "gradient_accumulation_steps": int(cfg["grad_accum"]),
        "learning_rate": float(cfg["learning_rate"]),
        "warmup_steps": float(cfg["warmup_ratio"]),  # a float in [0, 1) is a ratio of total steps
        "max_length": int(cfg["seq_len"]),
        "packing": False,
        "assistant_only_loss": True,
        # transformers >= 5.23 name; `gradient_checkpointing` is a deprecated alias there
        "activation_checkpointing": bool(cfg.get("gradient_checkpointing", True)),
        "activation_checkpointing_kwargs": {"use_reentrant": False},
        **precision_flags(cfg["precision"], cfg.get("compute_dtype")),
        "optim": cfg.get("optim") or defaults.OPTIM,
        "seed": int(cfg.get("seed", defaults.SEED)),
        "logging_steps": defaults.TRAIN_LOGGING_STEPS,
        "report_to": "none",
        "save_strategy": "no",
        "dataloader_num_workers": 0,
        "disable_tqdm": True,
        "use_cpu": cfg.get("device") == "cpu",
    }


def oom_step_down(cfg: dict[str, Any]) -> dict[str, Any] | None:
    """Next config after a CUDA OOM, or None when nothing is left to shrink.

    batch > 1: halve batch, double grad_accum (same effective batch, no truncation).
    batch == 1: halve seq_len (min MIN_SEQ_LEN) and double grad_accum (§9).
    """
    new = dict(cfg)
    if int(cfg["batch_size"]) > 1:
        new["batch_size"] = int(cfg["batch_size"]) // 2
        new["grad_accum"] = int(cfg["grad_accum"]) * 2
        return new
    if int(cfg["seq_len"]) <= defaults.MIN_SEQ_LEN:
        return None
    new["seq_len"] = max(defaults.MIN_SEQ_LEN, int(cfg["seq_len"]) // 2)
    new["grad_accum"] = int(cfg["grad_accum"]) * 2
    return new


def is_oom_error(exc: BaseException) -> bool:
    """torch.OutOfMemoryError, or a CUDA/bitsandbytes RuntimeError that says out of memory."""
    if type(exc).__name__ == "OutOfMemoryError":
        return True
    msg = str(exc).lower()
    return isinstance(exc, RuntimeError) and ("out of memory" in msg or "cudaerrormemoryallocation" in msg)


def nan_in_window(loss_curve: list[list[float]], window: int = defaults.NAN_GUARD_STEPS) -> bool:
    return any(step <= window and not math.isfinite(loss) for step, loss in loss_curve)


def percentile_len(lengths: list[int], q: float = 0.99) -> int:
    """Nearest-rank percentile (0 for an empty list)."""
    if not lengths:
        return 0
    s = sorted(lengths)
    k = max(0, min(len(s) - 1, math.ceil(q * len(s)) - 1))
    return int(s[k])


def prepare_messages(rows: list[dict[str, Any]], system_prompt: str = "") -> list[list[dict[str, str]]]:
    """Validate train.jsonl records (§8) and reduce each to [{role, content}]. Injects the spec's
    system prompt when a row has none (data build normally did it already). Raises BAD_DATA."""
    out: list[list[dict[str, str]]] = []
    problems: list[str] = []
    for i, row in enumerate(rows, 1):
        msgs = row.get("messages") if isinstance(row, dict) else None
        rid = row.get("id", f"row {i}") if isinstance(row, dict) else f"row {i}"
        if not isinstance(msgs, list) or not msgs:
            problems.append(f"{rid}: no messages")
            continue
        clean: list[dict[str, str]] = []
        for j, m in enumerate(msgs):
            if not isinstance(m, dict) or m.get("role") not in ROLES or not isinstance(m.get("content"), str):
                problems.append(f"{rid}: message {j} needs role in {list(ROLES)} and string content")
                break
            if m["role"] == "system" and j != 0:
                problems.append(f"{rid}: system message only allowed first")
                break
            clean.append({"role": m["role"], "content": m["content"]})
        else:
            if clean[-1]["role"] != "assistant" or not clean[-1]["content"].strip():
                problems.append(f"{rid}: last message must be a non-empty assistant target")
                continue
            if clean[0]["role"] != "system" and system_prompt:
                clean.insert(0, {"role": "system", "content": system_prompt})
            out.append(clean)
    if problems:
        shown = "; ".join(problems[:5]) + (f" (+{len(problems) - 5} more)" if len(problems) > 5 else "")
        raise FtmError("BAD_DATA", f"train.jsonl has {len(problems)} invalid row(s): {shown}",
                       hint="Rebuild the round's training set with `ftm data build` (it validates rows).")
    return out


def load_history(pp: ProjectPaths, rnd: int) -> list[dict[str, Any]]:
    """telemetry.json of earlier rounds, oldest first, each tagged with its round."""
    hist = []
    for n in range(1, rnd):
        t = read_json(pp.round_dir(n) / "telemetry.json")
        if isinstance(t, dict):
            entry = {"round": n, **t}
            if entry.get("max_row_tokens") is None:  # telemetry before it was recorded: the round's data stats
                stats = (read_json(pp.round_dir(n) / "train_config.json", default={}) or {}).get("data_stats") or {}
                if stats.get("max_tokens") and entry.get("seq_len"):
                    entry["max_row_tokens"] = min(int(stats["max_tokens"]), int(entry["seq_len"]))
            hist.append(entry)
    return hist


def build_telemetry(cfg: dict[str, Any], *, peak_vram_mb: float | None, vram_total_mb: float | None,
                    train_seconds: float, steps: int, loss_curve: list[list[float]], oom_retries: int,
                    extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """§7 telemetry fields (+ extras)."""
    final_loss = loss_curve[-1][1] if loss_curve else None
    return {
        "peak_vram_mb": round(peak_vram_mb, 1) if peak_vram_mb is not None else None,
        "vram_total_mb": round(vram_total_mb, 1) if vram_total_mb is not None else None,
        "train_seconds": round(train_seconds, 1),
        "steps": steps,
        "seconds_per_step": round(train_seconds / steps, 2) if steps else None,
        "final_loss": final_loss,
        "loss_curve": loss_curve,
        "oom_retries": oom_retries,
        "precision": cfg["precision"],
        "seq_len": cfg["seq_len"],
        "batch_size": cfg["batch_size"],
        "grad_accum": cfg["grad_accum"],
        "lora_r": cfg["lora_r"],
        "device": cfg["device"],
        **(extra or {}),
    }


def triton_warning(platform: str, device: str, compute_capability: tuple[int, int] | None,
                   triton_present: bool) -> str | None:
    if platform == "win32" and device == "cuda" and triton_present and compute_capability \
            and tuple(compute_capability) < (8, 0):
        return ("triton is installed in the train venv on Windows with a pre-Ampere GPU (sm_"
                f"{compute_capability[0]}{compute_capability[1]}); kernels that pick it up can fail. "
                "If training crashes inside triton, `pip uninstall triton-windows` in the train venv.")
    return None


# ==== I/O ============================================================================================
def _load_spec_system_prompt(pp: ProjectPaths) -> str:
    from .spec import load_spec
    return load_spec(pp.spec).system_prompt or ""


def ftm_models_in_vram(ps_models: list[dict[str, Any]]) -> list[str]:
    """Names of ftm's own Ollama models that hold VRAM (from /api/ps). Other models are the user's."""
    out = []
    for m in ps_models:
        name = str(m.get("name") or m.get("model") or "")
        if name.startswith(defaults.OLLAMA_MODEL_PREFIX) and int(m.get("size_vram") or 0) > 0:
            out.append(name)
    return out


def release_ollama_vram(ctx: Ctx, client: Any = None, wait_s: float = defaults.OLLAMA_UNLOAD_WAIT_S) -> list[str]:
    """Unload ftm-* models Ollama keeps resident (5 min keep-alive after eval / bench / MCP `ask`), so the
    VRAM check and QLoRA see the whole card. Best effort: Ollama being down is not an error here."""
    try:
        if client is None:
            from .ollama import OllamaClient
            client = OllamaClient()
        names = ftm_models_in_vram(client.ps())
        for name in names:
            client.unload(name)
        deadline = time.monotonic() + wait_s
        while names and time.monotonic() < deadline and ftm_models_in_vram(client.ps()):
            time.sleep(0.5)
    except (FtmError, ImportError) as e:
        ctx.log(f"could not check Ollama's resident models ({getattr(e, 'code', e)}); continuing")
        return []
    if names:
        ctx.log(f"unloaded Ollama model(s) {', '.join(names)} to free VRAM for training")
    return names


def pin_training_gpu(env: Any = None) -> int | None:
    """Make torch's cuda:0 the GPU `hardware.detect` sized the job for (most free VRAM, nvidia-smi index).

    CUDA numbers devices fastest-first by default, so on multi-GPU machines cuda:0 can be another card than
    the one measured. Must run before torch initialises CUDA; `detect` then honours the pin too.
    """
    from .hardware import chosen_gpu_index, cuda_pin_env

    env = os.environ if env is None else env
    idx = chosen_gpu_index()
    if idx is not None:
        env.update(cuda_pin_env(idx))
    return idx


def _resolve_config(paths: Paths, project: Project, pp: ProjectPaths, rnd: int, args: dict[str, Any],
                    data_stats: dict[str, Any]) -> dict[str, Any]:
    from .hardware import detect
    from .profile import resolve_train_config

    plan = read_json(pp.round_dir(rnd) / "plan.json", default={}) or {}
    overrides = merge_overrides(project.overrides, plan.get("changes"), args)
    smoke = bool(args.get("smoke"))
    hw = detect(paths.home)
    cfg = cfg_dict(resolve_train_config(hw, load_history(pp, rnd), overrides, data_stats, smoke=smoke))
    # what the run started with: later rounds judge VRAM headroom against it (profile.vram_need_fraction)
    cfg["os"] = hw.get("os")
    if hw.get("accelerator") == "cuda":
        cfg["vram_free_mb"] = round(float(hw.get("usable_vram_gb") or 0.0) * 1024)
    if smoke:  # tiny model on CPU, fp32, no quantization
        cfg.update(base_model=args.get("model") or defaults.SMOKE_MODEL, base_revision=args.get("revision"),
                   device="cpu", method="lora", precision="fp32", gradient_checkpointing=False)
        cfg["max_steps"] = int(args.get("max_steps") or defaults.SMOKE_MAX_STEPS)
    else:  # project.json pins the base model the project was created with
        cfg.update(base_model=project.base_model, base_revision=project.base_revision)
    return cfg


def _token_lengths(tokenizer: Any, conversations: list[list[dict[str, str]]]) -> list[int]:
    return [len(tokenizer(chatml.render_prompt(c, add_generation_prompt=False), add_special_tokens=False)
                ["input_ids"]) for c in conversations]


def check_template(tokenizer: Any, conversations: list[list[dict[str, str]]]) -> None:
    """Every row must render identically via TRAIN_CHAT_TEMPLATE and chatml (= what Ollama serves),
    and the loss mask must cover exactly the assistant content + <|im_end|>."""
    for k, conv in enumerate(conversations):
        ours = tokenizer.apply_chat_template(conv, chat_template=TRAIN_CHAT_TEMPLATE, tokenize=False)
        ref, spans = chatml.render_with_spans(conv)
        if ours != ref:
            raise FtmError("TEMPLATE_MISMATCH", f"Training template renders row {k} differently from chatml",
                           hint="ftm.train.TRAIN_CHAT_TEMPLATE and ftm.chatml diverged; keep them identical.")
        if k == 0:
            enc = tokenizer.apply_chat_template(conv, chat_template=TRAIN_CHAT_TEMPLATE, tokenize=True,
                                                return_dict=True, return_assistant_tokens_mask=True)
            masked = tokenizer.decode([t for t, m in zip(enc["input_ids"], enc["assistant_masks"]) if m])
            expected = "".join(ref[a:b] for a, b in spans)
            if masked != expected:
                raise FtmError("TEMPLATE_MISMATCH", "Assistant loss mask does not match the assistant spans",
                               hint=f"Mask decodes to {masked[:80]!r}, expected {expected[:80]!r}.")


def _load_model(cfg: dict[str, Any]) -> Any:
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    dtype = getattr(torch, PRECISION_DTYPE[cfg["precision"]])  # storage dtype of non-quantized weights
    compute = getattr(torch, cfg.get("compute_dtype") or PRECISION_DTYPE[cfg["precision"]])
    # use_kernels=False: transformers 5.27 defaults to kernelizing from the Hub (USE_HUB_KERNELS=YES), which
    # downloads kernels-community/liger-kernels and imports triton -> crash on Windows / pre-Ampere.
    common = {"revision": cfg.get("base_revision"), "dtype": dtype, "attn_implementation": "sdpa",
              "use_kernels": False}
    if cfg["device"] == "cuda" and cfg["method"] == "qlora":
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                 bnb_4bit_compute_dtype=compute)
        return AutoModelForCausalLM.from_pretrained(cfg["base_model"], quantization_config=bnb,
                                                    device_map={"": 0}, **common)
    model = AutoModelForCausalLM.from_pretrained(cfg["base_model"], **common)
    return model.to(cfg["device"]) if cfg["device"] != "cpu" else model


def _make_callback(ctx: Ctx, state: dict[str, Any]) -> Any:
    from transformers import TrainerCallback

    class _Progress(TrainerCallback):
        # on_log runs right after on_step_end on logging steps: report there so the message carries this step's loss
        def on_log(self, args, st, control, logs=None, **kw):
            if logs and "loss" in logs:
                loss = float(logs["loss"])
                state["loss_curve"].append([int(st.global_step), round(loss, 5) if math.isfinite(loss) else loss])
                if nan_in_window(state["loss_curve"][-1:]):
                    state["nan"] = True
                    control.should_training_stop = True
                ctx.progress(int(st.global_step), int(st.max_steps),
                             f"train step {st.global_step}/{st.max_steps} loss {loss:.4f}")

        def on_step_end(self, args, st, control, **kw):
            if args.logging_steps and st.global_step % args.logging_steps:  # not a logging step
                ctx.progress(int(st.global_step), int(st.max_steps), f"train step {st.global_step}/{st.max_steps}")

    return _Progress()


def gemm_tflops(dtype_name: str, m: int = 512, k: int = 2048, n: int = 6144, iters: int = 8) -> float:
    """Measured matmul throughput on cuda:0 (about 0.1 s)."""
    import torch
    dt = getattr(torch, dtype_name)
    a = torch.randn(m, k, device="cuda", dtype=dt)
    w = torch.randn(n, k, device="cuda", dtype=dt)
    a @ w.t()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(iters):
        a @ w.t()
    torch.cuda.synchronize()
    secs = (time.perf_counter() - t) / iters
    del a, w
    return round(2 * m * k * n / secs / 1e12, 3)


def _free_cuda() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def fit_rows(conversations: list[Any], lengths: list[int], seq_len: int) -> tuple[list[Any], int]:
    """Drop rows longer than seq_len instead of truncating them (a cut-off target teaches the model to stop
    mid-answer). If that would drop more than half the data, keep everything (truncated) instead."""
    keep = [c for c, n in zip(conversations, lengths) if n <= seq_len]
    if len(keep) * 2 < len(conversations):
        return list(conversations), 0
    return keep, len(conversations) - len(keep)


def max_row_tokens(lengths: list[int], seq_len: int, dropped: bool) -> int | None:
    """Longest row a run processes: rows over seq_len are left out when `dropped`, else truncated to seq_len."""
    kept = [n for n in lengths if n <= seq_len] if dropped else list(lengths)
    return min(max(kept), seq_len) if kept else None


def _train_once(ctx: Ctx, cfg: dict[str, Any], tokenizer: Any, conversations: list[list[dict[str, str]]],
                round_dir: Path) -> dict[str, Any]:
    """One attempt. Returns {"status": "ok"|"oom"|"nan", ...}; frees all GPU memory before returning."""
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import set_seed
    from trl import SFTConfig, SFTTrainer

    state: dict[str, Any] = {"loss_curve": [], "nan": False}
    work_dir = round_dir / ".trainer"
    model = trainer = None
    cuda = cfg["device"] == "cuda"
    shutil.rmtree(work_dir, ignore_errors=True)  # left behind by a killed/cancelled run
    try:
        if cuda:
            torch.cuda.reset_peak_memory_stats(0)
        set_seed(int(cfg["seed"]))
        t0 = time.monotonic()
        ctx.progress(0, None, f"loading {cfg['base_model']} ({cfg['method']}, {cfg['precision']})")
        model = _load_model(cfg)
        lora = LoraConfig(r=int(cfg["lora_r"]), lora_alpha=int(cfg["lora_alpha"]),
                          lora_dropout=float(cfg["lora_dropout"]), target_modules="all-linear",
                          task_type="CAUSAL_LM", bias="none", revision=cfg.get("base_revision"))
        model = get_peft_model(model, lora)
        for p in model.parameters():  # fp16 AMP cannot unscale fp16 grads: keep trainables fp32
            if p.requires_grad and p.dtype != torch.float32:
                p.data = p.data.float()
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        load_seconds = time.monotonic() - t0

        ds = Dataset.from_list([{"messages": c} for c in conversations])
        trainer = SFTTrainer(model=model, args=SFTConfig(**sft_kwargs(cfg, str(work_dir))),
                             train_dataset=ds, processing_class=tokenizer,
                             callbacks=[_make_callback(ctx, state)])
        if trainer.chat_template not in (None, TRAIN_CHAT_TEMPLATE):
            raise FtmError("TEMPLATE_SWAPPED", "TRL replaced the ftm training chat template",
                           hint="TRL changed its template handling; reinstall the pinned trl (`ftm setup`).")
        t1 = time.monotonic()
        trainer.train()
        train_seconds = time.monotonic() - t1
        if state["nan"]:
            return {"status": "nan", "loss_curve": state["loss_curve"]}
        adapter_dir = round_dir / "adapter"
        if adapter_dir.exists():
            shutil.rmtree(adapter_dir)
        trainer.model.save_pretrained(str(adapter_dir))
        return {
            "status": "ok",
            "loss_curve": state["loss_curve"],
            "steps": int(trainer.state.global_step),
            "train_seconds": train_seconds,
            "load_seconds": load_seconds,
            "trainable_params": trainable,
            "peak_vram_mb": torch.cuda.max_memory_reserved(0) / 2**20 if cuda else None,
            "peak_alloc_mb": torch.cuda.max_memory_allocated(0) / 2**20 if cuda else None,
        }
    except Exception as e:
        if cfg["device"] in ("cuda", "mps") and is_oom_error(e):
            ctx.log(f"{cfg['device'].upper()} out of memory: {str(e).splitlines()[0][:200]}")
            return {"status": "oom", "error": str(e).splitlines()[0][:300]}
        raise
    finally:
        model = trainer = None
        shutil.rmtree(work_dir, ignore_errors=True)
        _free_cuda()


def run(ctx: Ctx, paths: Paths, pp: ProjectPaths, rnd: int, args: dict[str, Any] | None = None) -> dict[str, Any]:
    """Train round `rnd`; write train_config.json, adapter/, telemetry.json. Returns the job result."""
    gpu_index = pin_training_gpu()  # before torch touches CUDA
    import torch
    from transformers import AutoTokenizer

    args = dict(args or {})
    rnd = int(rnd)
    smoke = bool(args.get("smoke"))
    project = Project.load(pp)
    round_dir = pp.round_dir(rnd)
    train_file = round_dir / "train.jsonl"
    if not train_file.exists():
        raise FtmError("NO_TRAIN_DATA", f"{train_file} does not exist",
                       hint=f"Build it first: `ftm data build --round {rnd}`.")
    free_gb = shutil.disk_usage(pp.root).free / 1024**3
    if free_gb < defaults.DISK_RESERVE_GB:
        raise FtmError("DISK", f"Only {free_gb:.1f} GB free on the project drive",
                       hint=f"Free at least {defaults.DISK_RESERVE_GB} GB (e.g. `ftm prune`) and retry.",
                       retryable=True)
    conversations = prepare_messages(read_jsonl(train_file), _load_spec_system_prompt(pp))
    if not conversations:
        raise FtmError("NO_TRAIN_DATA", f"{train_file} has no rows", hint="Add data and rebuild the round.")

    if smoke:
        tok_id, tok_rev = args.get("model") or defaults.SMOKE_MODEL, args.get("revision")
    else:
        tok_id, tok_rev = project.base_model, project.base_revision
    tokenizer = AutoTokenizer.from_pretrained(tok_id, revision=tok_rev)
    tokenizer.chat_template = TRAIN_CHAT_TEMPLATE
    check_template(tokenizer, conversations)
    lengths = _token_lengths(tokenizer, conversations)
    data_stats = {"rows": len(conversations), "p99_tokens": percentile_len(lengths, 0.99),
                  "max_tokens": max(lengths), "mean_tokens": round(sum(lengths) / len(lengths), 1),
                  "tokens": sum(lengths)}

    if not smoke:  # before the VRAM check in _resolve_config (hardware.detect counts Ollama's models as used)
        release_ollama_vram(ctx)
    cfg = _resolve_config(paths, project, pp, rnd, args, data_stats)
    warnings: list[str] = []
    cc = None
    if cfg["device"] == "cuda":
        if not torch.cuda.is_available():
            raise FtmError("NO_GPU", "The config wants CUDA but torch sees no CUDA device",
                           hint="Check `nvidia-smi`; rerun `ftm setup` if the train venv has a CPU-only torch.")
        cc = torch.cuda.get_device_capability(0)
        if cfg["precision"] == "bf16" and cc[0] + cc[1] / 10 < defaults.BF16_MIN_COMPUTE_CAP:
            warnings.append(f"cuda:0 ({torch.cuda.get_device_name(0)}, cc {cc[0]}.{cc[1]}) has no bf16; "
                            "training in fp16 instead")
            ctx.log("WARNING " + warnings[-1])
            cfg["precision"] = "fp16"
        if cfg["method"] == "qlora" and cfg["precision"] == "fp16":
            gemm = {"fp16": gemm_tflops("float16"), "fp32": gemm_tflops("float32")}
            cfg["compute_dtype"] = compute_dtype_for("fp16", gemm["fp16"], gemm["fp32"])
            cfg["gemm_tflops"] = gemm
            if cfg["compute_dtype"] == "float32":
                ctx.log(f"fp16 GEMM {gemm['fp16']} TFLOPs vs fp32 {gemm['fp32']}: 4-bit layers compute in fp32, "
                        "fp16 weights, AMP off")
    elif cfg["device"] == "mps" and not torch.backends.mps.is_available():
        raise FtmError("NO_GPU", "The config wants Apple MPS but torch reports it unavailable",
                       hint="Update macOS / torch, or run `ftm setup` again.")
    tw = triton_warning(sys.platform, cfg["device"], cc, importlib.util.find_spec("triton") is not None)
    if tw:
        warnings.append(tw)
        ctx.log("WARNING " + tw)

    write_json(round_dir / "train_config.json", {**cfg, "resolved": now_iso(), "data_stats": data_stats})
    shown = {k: cfg[k] for k in ("device", "method", "precision", "seq_len", "batch_size", "grad_accum", "lora_r")}
    ctx.log(f"train {pp.name} {round_name(rnd)}: {len(conversations)} rows, {shown}")

    started, t_all = now_iso(), time.monotonic()
    oom_retries, nan_restart = 0, False
    while True:
        rows, n_dropped = fit_rows(conversations, lengths, int(cfg["seq_len"]))
        n_long = sum(1 for n in lengths if n > int(cfg["seq_len"]))
        if n_dropped:
            msg = f"{n_dropped} row(s) longer than seq_len {cfg['seq_len']} left out of training (not truncated)"
        elif n_long:
            msg = f"{n_long} row(s) longer than seq_len {cfg['seq_len']} are truncated (too many to leave out)"
        else:
            msg = None
        if msg and msg not in warnings:
            warnings.append(msg)
            ctx.log("WARNING " + msg)
        out = _train_once(ctx, cfg, tokenizer, rows, round_dir)
        if out["status"] == "oom":
            nxt = oom_step_down(cfg)
            if nxt is None or oom_retries >= defaults.MAX_OOM_RETRIES:
                raise FtmError(
                    "OOM", f"{cfg['device'].upper()} out of memory after {oom_retries} retr{'y' if oom_retries == 1 else 'ies'} "
                           f"(seq_len {cfg['seq_len']}, batch {cfg['batch_size']})",
                    hint="Another program is probably holding VRAM (games, GPU browser tabs, a loaded Ollama "
                         "model; see nvidia-smi). Close it and retry, or force a smaller window with "
                         "`ftm plan --change seq_len=512`.", retryable=True)
            oom_retries += 1
            ctx.log(f"OOM retry {oom_retries}: seq_len {cfg['seq_len']}->{nxt['seq_len']}, batch "
                    f"{cfg['batch_size']}->{nxt['batch_size']}, grad_accum {cfg['grad_accum']}->{nxt['grad_accum']}")
            cfg = nxt
            continue
        if out["status"] == "nan":
            if nan_restart or cfg["precision"] == "fp32":
                raise FtmError("NAN_LOSS", "Training loss became NaN even in fp32",
                               hint="Lower the learning rate (`ftm plan --change learning_rate=0.0001`) and "
                                    "check train.jsonl for empty or garbage targets.")
            nan_restart = True
            warnings.append(f"NaN loss in the first {defaults.NAN_GUARD_STEPS} steps with {cfg['precision']}; "
                            "restarted in fp32")
            ctx.log(warnings[-1])
            cfg = {**cfg, "precision": "fp32", "compute_dtype": "float32"}
            continue
        break

    final = out["loss_curve"][-1][1] if out["loss_curve"] else None
    if final is None or not math.isfinite(final):
        raise FtmError("NAN_LOSS", f"Training finished with a non-finite loss ({final})",
                       hint="Lower the learning rate (`ftm plan --change learning_rate=0.0001`) and retry.")
    vram_total = torch.cuda.get_device_properties(0).total_memory / 2**20 if cfg["device"] == "cuda" else None
    if out.get("peak_vram_mb") and vram_total and out["peak_vram_mb"] > vram_total:
        warnings.append("peak reserved VRAM exceeded the card: the driver spilled to shared system memory "
                        "(slow); a smaller seq_len or batch is advised")
    telemetry = build_telemetry(
        cfg, peak_vram_mb=out.get("peak_vram_mb"), vram_total_mb=vram_total,
        train_seconds=out["train_seconds"], steps=out["steps"], loss_curve=out["loss_curve"],
        oom_retries=oom_retries,
        extra={"nan_restart": nan_restart, "method": cfg["method"],
               "compute_dtype": cfg.get("compute_dtype") or PRECISION_DTYPE[cfg["precision"]],
               "amp": next((k for k, v in precision_flags(cfg["precision"], cfg.get("compute_dtype")).items() if v),
                           None),
               "gemm_tflops": cfg.get("gemm_tflops"), "base_model": cfg["base_model"],
               "base_revision": cfg.get("base_revision"), "rows": len(rows), "rows_total": len(conversations),
               "epochs": cfg["epochs"], "max_steps": cfg.get("max_steps", -1),
               "learning_rate": cfg["learning_rate"], "trainable_params": out["trainable_params"],
               "peak_alloc_mb": round(out["peak_alloc_mb"], 1) if out.get("peak_alloc_mb") else None,
               "load_seconds": round(out["load_seconds"], 1),
               "total_seconds": round(time.monotonic() - t_all, 1),
               "os": cfg.get("os"), "vram_free_mb": cfg.get("vram_free_mb") if cfg["device"] == "cuda" else None,
               # what drove activation memory: the longest row trained (no packing) and checkpointing
               "max_row_tokens": max_row_tokens(lengths, int(cfg["seq_len"]), dropped=bool(n_dropped)),
               "gradient_checkpointing": bool(cfg.get("gradient_checkpointing", True)),
               "gpu": torch.cuda.get_device_name(0) if cfg["device"] == "cuda" else None,
               "gpu_index": gpu_index if cfg["device"] == "cuda" else None,
               "compute_capability": f"{cc[0]}.{cc[1]}" if cc else None,
               "versions": _versions(), "smoke": smoke, "warnings": warnings,
               "started": started, "ended": now_iso()})
    if oom_retries or nan_restart:  # record what was actually used for the saved adapter
        write_json(round_dir / "train_config.json",
                   {**cfg, "resolved": now_iso(), "data_stats": data_stats,
                    "adjusted": {"oom_retries": oom_retries, "nan_restart": nan_restart}})
    write_json(round_dir / "telemetry.json", telemetry)
    ctx.progress(out["steps"], out["steps"], f"done: final loss {final:.4f}")
    adapter = round_dir / "adapter"
    return {
        "round": rnd,
        "adapter": str(adapter),
        "steps": out["steps"],
        "final_loss": final,
        "train_seconds": telemetry["train_seconds"],
        "peak_vram_mb": telemetry["peak_vram_mb"],
        "oom_retries": oom_retries,
        "precision": cfg["precision"],
        "warnings": warnings,
        "artifacts": [str(adapter), str(round_dir / "telemetry.json"), str(round_dir / "train_config.json")],
    }


def _versions() -> dict[str, str]:
    out = {}
    for mod in ("torch", "transformers", "peft", "trl", "bitsandbytes"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            out[mod] = "missing"
    return out
