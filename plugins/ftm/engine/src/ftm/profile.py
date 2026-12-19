"""Resolve the training configuration from hardware, past telemetry, data and overrides (§9).

Pure: no I/O, no torch. `resolve_train_config` is the only entry point the workers need;
`validate_overrides` lets `ftm plan` check `--change` keys without hardware.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

from . import defaults
from .util import FtmError


@dataclass
class TrainConfig:
    base_model: str
    base_revision: str
    method: str  # qlora | lora
    precision: str  # fp16 | bf16 | fp32
    seq_len: int
    batch_size: int
    grad_accum: int
    lora_r: int
    lora_alpha: int
    lora_dropout: float
    learning_rate: float
    epochs: int
    warmup_ratio: float
    max_steps: int  # -1 = run `epochs`
    seed: int
    gradient_checkpointing: bool
    optim: str
    device: str  # cuda | mps | cpu
    # each real or feedback (user-provided) row appears this many times in train.jsonl; applied by
    # `ftm data build` after golden/dedupe filtering, so it upweights the user's own labels
    real_repeat: int = 1
    reasons: list[str] = field(default_factory=list)  # human-readable trail of each decision

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# key -> (type, check, description); types are applied after JSON/CLI parsing
_INT, _FLOAT, _BOOL, _STR = "int", "float", "bool", "str"
OVERRIDE_KEYS: dict[str, tuple[str, str]] = {
    "seq_len": (_INT, f"integer {128}..{defaults.MAX_SEQ_LEN}"),
    "batch_size": (_INT, "integer 1..64"),
    "grad_accum": (_INT, "integer 1..256"),
    "lora_r": (_INT, "integer 1..256"),
    "lora_alpha": (_INT, "integer 1..512"),
    "lora_dropout": (_FLOAT, "number 0..0.5"),
    "learning_rate": (_FLOAT, "number in (0, 0.01]"),
    "epochs": (_INT, "integer 1..20"),
    "warmup_ratio": (_FLOAT, "number 0..0.5"),
    "max_steps": (_INT, "-1 or a positive integer"),
    "seed": (_INT, "integer >= 0"),
    "real_repeat": (_INT, "integer 1..5 (copies of each real row in the training set)"),
    "gradient_checkpointing": (_BOOL, "true or false"),
    "optim": (_STR, "adamw_torch | adamw_torch_fused | paged_adamw_8bit | adamw_8bit | adafactor"),
    "precision": (_STR, "fp16 | bf16 | fp32 (must be supported by the device)"),
}
FIXED_KEYS = {"base_model", "base_revision", "device", "method"}
IGNORED_KEYS = {"smoke"}  # run-mode flags that travel with plan changes but are not config
OPTIMS = {"adamw_torch", "adamw_torch_fused", "paged_adamw_8bit", "adamw_8bit", "adafactor"}
_RANGES: dict[str, tuple[float, float]] = {
    "seq_len": (128, defaults.MAX_SEQ_LEN), "batch_size": (1, 64), "grad_accum": (1, 256),
    "lora_r": (1, 256), "lora_alpha": (1, 512), "lora_dropout": (0.0, 0.5),
    "learning_rate": (1e-12, 0.01), "epochs": (1, 20), "warmup_ratio": (0.0, 0.5),
    "seed": (0, 2**31 - 1), "real_repeat": (1, 5),
}


def _bad(key: str, value: Any, expected: str) -> FtmError:
    return FtmError("BAD_OVERRIDE", f"Override {key}={value!r} is invalid: expected {expected}.",
                    hint=f"Fix the value in `ftm plan --change {key}=...`.")


def _coerce(key: str, value: Any) -> Any:
    kind, expected = OVERRIDE_KEYS[key]
    if kind == _BOOL:
        if isinstance(value, bool):
            return value
        if isinstance(value, str) and value.lower() in ("true", "false"):
            return value.lower() == "true"
        raise _bad(key, value, expected)
    if kind == _STR:
        if not isinstance(value, str):
            raise _bad(key, value, expected)
        return value.strip()
    if isinstance(value, bool):
        raise _bad(key, value, expected)
    try:
        num = float(value)
    except (TypeError, ValueError):
        raise _bad(key, value, expected) from None
    if kind == _INT:
        if num != int(num):
            raise _bad(key, value, expected)
        return int(num)
    return num


def validate_overrides(overrides: dict[str, Any] | None, hw: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return normalised overrides; raise FtmError(BAD_OVERRIDE) on any unknown key or bad value.

    With `hw` the precision override is also checked against the device.
    """
    out: dict[str, Any] = {}
    for key, value in (overrides or {}).items():
        if key in IGNORED_KEYS:
            continue
        if key in FIXED_KEYS:
            raise FtmError("BAD_OVERRIDE", f"`{key}` cannot be overridden; it is fixed by the hardware and "
                           "the pinned base model.", hint=f"Remove `{key}` from the plan changes.")
        if key not in OVERRIDE_KEYS:
            raise FtmError("BAD_OVERRIDE", f"Unknown override key {key!r}.",
                           hint="Allowed keys: " + ", ".join(sorted(OVERRIDE_KEYS)) + ".")
        v = _coerce(key, value)
        if key in _RANGES:
            lo, hi = _RANGES[key]
            if not lo <= v <= hi:
                raise _bad(key, value, OVERRIDE_KEYS[key][1])
        if key == "max_steps" and not (v == -1 or v > 0):
            raise _bad(key, value, OVERRIDE_KEYS[key][1])
        if key == "optim" and v not in OPTIMS:
            raise _bad(key, value, OVERRIDE_KEYS[key][1])
        if key == "precision":
            if v not in ("fp16", "bf16", "fp32"):
                raise _bad(key, value, OVERRIDE_KEYS[key][1])
            if hw is not None:
                _check_precision(v, hw)
        out[key] = v
    return out


def _cc(hw: dict[str, Any]) -> float | None:
    try:
        return float(hw.get("compute_capability")) if hw.get("compute_capability") else None
    except (TypeError, ValueError):
        return None


def _check_precision(p: str, hw: dict[str, Any]) -> None:
    accel = hw.get("accelerator")
    cc = _cc(hw)
    if p == "bf16" and accel == "cuda" and (cc is None or cc < defaults.BF16_MIN_COMPUTE_CAP):
        raise FtmError("BAD_OVERRIDE", f"precision=bf16 needs compute capability >= "
                       f"{defaults.BF16_MIN_COMPUTE_CAP}; this GPU has {cc or 'unknown'}.",
                       hint="Use precision=fp16 (the default on this GPU).")
    if p == "fp16" and accel == "cpu":
        raise FtmError("BAD_OVERRIDE", "precision=fp16 is not supported for CPU training.",
                       hint="Use precision=fp32 on CPU.")
    if p != "fp32" and accel == "mps":  # §2: LoRA in fp32 on Apple MPS
        raise FtmError("BAD_OVERRIDE", f"precision={p} is not supported for LoRA on Apple MPS.",
                       hint="Use precision=fp32 (the default on Apple Silicon).")


def precision_for(hw: dict[str, Any]) -> str:
    accel = hw.get("accelerator")
    if accel == "cuda":
        cc = _cc(hw)
        return "bf16" if cc is not None and cc >= defaults.BF16_MIN_COMPUTE_CAP else "fp16"
    return "fp32"


def tier_for(usable_gb: float) -> tuple[float, int, int, int, int, int] | None:
    """The CUDA VRAM tier for this much usable VRAM, or None when below the minimum."""
    for tier in sorted(defaults.VRAM_TIERS, key=lambda t: -t[0]):
        if usable_gb >= tier[0]:
            return tier
    return None


def data_seq_cap(data_stats: dict[str, Any] | None) -> int | None:
    """Longest tokenised row (p99 if the max is unknown) rounded up to SEQ_LEN_ROUND, min MIN_SEQ_LEN.

    The max, not a percentile: a row longer than seq_len would lose the end of its answer (and the
    end-of-turn token), which teaches the model to stop mid-output. None without stats.
    """
    if not data_stats:
        return None
    longest = data_stats.get("max_tokens", data_stats.get("p99_tokens"))
    if longest is None:
        return None
    r = defaults.SEQ_LEN_ROUND
    return max(defaults.MIN_SEQ_LEN, int(math.ceil(float(longest) / r) * r))


def last_telemetry(history: list[dict[str, Any]] | None, device: str,
                   vram_total_mb: int | None) -> dict[str, Any] | None:
    """Most recent telemetry usable for fitting: same device kind and (on CUDA) the same-size GPU.

    `history` items are telemetry dicts (§7 telemetry.json) or dicts holding one under "telemetry",
    oldest first.
    """
    for entry in reversed(history or []):
        if not isinstance(entry, dict):
            continue
        t = entry.get("telemetry") if isinstance(entry.get("telemetry"), dict) else entry
        if not t.get("peak_vram_mb") or not t.get("vram_total_mb"):
            continue
        if t.get("device") and t["device"] != device:
            return None
        if vram_total_mb and abs(int(t["vram_total_mb"]) - vram_total_mb) > 0.1 * vram_total_mb:
            return None  # different GPU
        return t
    return None


def _telemetry(entry: Any) -> dict[str, Any] | None:
    if not isinstance(entry, dict):
        return None
    return entry.get("telemetry") if isinstance(entry.get("telemetry"), dict) else entry


def _f(v: Any) -> float | None:
    try:
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def cuda_context_gb(os_kind: str | None) -> float:
    return defaults.CUDA_CONTEXT_GB["windows" if os_kind == "windows" else "other"]


def vram_slack_gb(os_kind: str | None) -> float:
    """VRAM other programs give back under pressure (Windows/WDDM only; elsewhere none is assumed)."""
    return defaults.WDDM_VRAM_SLACK_GB if os_kind == "windows" else 0.0


_DTYPE_BYTES = {"fp16": 2, "bf16": 2, "fp32": 4}


def run_tokens(seq_len: int, max_row_tokens: Any = None) -> int:
    """Longest sequence a run actually processes: its longest row (no packing, dynamic padding), at most seq_len."""
    longest = _f(max_row_tokens)
    return min(int(seq_len), int(longest)) if longest else int(seq_len)


def _covers(t: dict[str, Any], plan: dict[str, Any]) -> bool:
    """Is the measured run `t` at least as large, in every way that adds VRAM, as the planned run?"""
    if run_tokens(int(t.get("seq_len") or 0), t.get("max_row_tokens")) < plan["tokens"]:
        return False
    if int(t.get("batch_size") or 0) < plan["batch_size"] or int(t.get("lora_r") or 0) < plan["lora_r"]:
        return False
    if _DTYPE_BYTES.get(str(t.get("precision")), 0) < _DTYPE_BYTES.get(plan["precision"], 4):
        return False  # unknown precision never covers
    # without activation checkpointing every layer keeps its activations; old telemetry did not record the flag,
    # and the default (on) is assumed there, so it only covers plans that keep it on
    return t.get("gradient_checkpointing") is False or plan["gradient_checkpointing"] is not False


def measured_need(history: list[dict[str, Any]] | None, vram_total_mb: float | None, plan: dict[str, Any],
                  os_kind: str | None) -> dict[str, Any] | None:
    """VRAM (GB) the planned QLoRA run needs on this GPU, measured by earlier runs, or None without evidence.

    `plan`: tokens (longest row it will process), batch_size, lora_r, precision, gradient_checkpointing.
    Evidence: clean CUDA QLoRA runs (no OOM retry, no spill, not smoke) on a same-size GPU that cover the plan
    (`_covers`). Each is an upper bound, so the closest one is used: among the covering runs of the smallest size
    (tokens, batch, lora_r) the highest peak reserved VRAM (repeats of that size hedge allocator noise), plus the
    CUDA context."""
    covering: list[tuple[tuple[int, int, int], float, Any]] = []
    for entry in history or []:
        t = _telemetry(entry)
        if not t or t.get("device") != "cuda" or t.get("smoke") or int(t.get("oom_retries") or 0):
            continue
        if t.get("method") not in (None, "qlora") or any("spilled" in str(w) for w in t.get("warnings") or []):
            continue
        peak, total = _f(t.get("peak_vram_mb")), _f(t.get("vram_total_mb"))
        if not peak or not total or not vram_total_mb or abs(total - vram_total_mb) > 0.1 * vram_total_mb:
            continue
        if not _covers(t, plan):
            continue
        size = (run_tokens(int(t["seq_len"]), t.get("max_row_tokens")), int(t["batch_size"]), int(t["lora_r"]))
        covering.append((size, peak, entry.get("round")))
    if not covering:
        return None
    smallest = min(c[0] for c in covering)
    size, peak, rnd = max((c for c in covering if c[0] == smallest), key=lambda c: c[1])
    return {"peak_vram_mb": peak, "round": rnd, "need_gb": round(peak / 1024 + cuda_context_gb(os_kind), 2)}


def vram_need_fraction(t: dict[str, Any], free_gb: float | None = None, os_kind: str | None = None) -> float | None:
    """A run's VRAM need (peak reserved + CUDA context) as a share of the VRAM available for training: `free_gb`
    (plus the Windows slack), else the free VRAM the run itself started with (telemetry `vram_free_mb`/`os`).
    Old telemetry without either: peak / card total, as before. None without a peak."""
    peak = _f(t.get("peak_vram_mb"))
    if not peak:
        return None
    os_kind = os_kind or t.get("os")
    if free_gb is None and _f(t.get("vram_free_mb")):
        free_gb = float(t["vram_free_mb"]) / 1024
    if free_gb:
        return (peak / 1024 + cuda_context_gb(os_kind)) / (free_gb + vram_slack_gb(os_kind))
    total = _f(t.get("vram_total_mb"))
    return peak / total if total else None


def resolve_train_config(hw: dict[str, Any], history: list[dict[str, Any]] | None,
                         overrides: dict[str, Any] | None, data_stats: dict[str, Any] | None = None,
                         smoke: bool = False) -> TrainConfig:
    """Pick method/precision/tier for the hardware, fit it to the last run, cap by data, apply overrides."""
    clean = validate_overrides(overrides, hw)
    reasons: list[str] = []
    accel = hw.get("accelerator", "cpu")
    usable = float(hw.get("usable_vram_gb") or 0.0)
    gpu = hw.get("gpu") or {}
    device = accel
    os_kind = hw.get("os")

    if accel == "cuda":
        tier = tier_for(usable)
        if tier is None and not smoke:
            # Below the first-run minimum: an earlier clean run on this GPU at least as large as the run planned
            # here (lowest tier, data cap, overrides) says what it really needs.
            lowest = min(defaults.VRAM_TIERS, key=lambda t: t[0])
            cap = data_seq_cap(data_stats)
            plan_seq = int(clean.get("seq_len") or (min(lowest[1], cap) if cap else lowest[1]))
            plan = {"tokens": run_tokens(plan_seq, (data_stats or {}).get("max_tokens")),
                    "batch_size": int(clean.get("batch_size") or lowest[2]),
                    "lora_r": int(clean.get("lora_r") or lowest[4]),
                    "precision": clean.get("precision") or precision_for(hw),
                    "gradient_checkpointing": clean.get("gradient_checkpointing", True)}
            m = measured_need(history, gpu.get("vram_total_mb"), plan, os_kind)
            slack = vram_slack_gb(os_kind)
            if m is not None and usable + slack >= m["need_gb"]:
                tier = lowest
                run = f"r{int(m['round']):03d}" if isinstance(m.get("round"), int) else "an earlier run"
                reasons.append(f"cuda: {usable:.2f} GB free is under the {defaults.MIN_CUDA_USABLE_VRAM_GB:.1f} GB "
                               f"first-run minimum, but {run} measured {m['need_gb']:.2f} GB for a run this size on "
                               f"this GPU" + (f" (Windows frees ~{slack:.1f} GB more under pressure)" if slack else ""))
            else:
                # the threshold that really applies: the measured need (less the slack), and never above the
                # first-run minimum, which admits any run on its own
                need = (min(m["need_gb"] - slack, defaults.MIN_CUDA_USABLE_VRAM_GB) if m is not None
                        else defaults.MIN_CUDA_USABLE_VRAM_GB)
                ran_here = last_telemetry(history, "cuda", gpu.get("vram_total_mb")) is not None
                why = (" (measured by earlier runs on this GPU)." if m is not None else
                       " (no earlier run on this GPU was at least this large: a larger seq_len, batch_size, lora_r "
                       "or precision, or gradient_checkpointing off, needs the first-run minimum)." if ran_here
                       else ".")
                raise FtmError(
                    "LOW_VRAM", f"Only {usable:.2f} GB of VRAM is free; QLoRA training needs {need:.2f} GB" + why,
                    hint="Close programs using the GPU (games, browsers, Ollama models), then retry. "
                    "`ftm doctor` shows what is in use.", retryable=True, next_actions=["ftm doctor"])
        if tier is None:
            tier, device = defaults.CPU_SMOKE_TIER, "cpu"
            reasons.append(f"smoke: {usable:.2f} GB VRAM free is too little, using the CPU smoke tier")
        elif not reasons:
            reasons.append(f"cuda tier >= {tier[0]} GB (usable {usable:.2f} GB)")
    elif accel == "mps":
        ram = float(hw.get("ram_gb") or 0.0)
        if ram < defaults.MPS_MIN_RAM_GB and not smoke:  # fp32 weights alone are ~8.1 GB
            raise FtmError(
                "LOW_UNIFIED_MEMORY", f"{ram:g} GB unified memory is too little: LoRA on Apple MPS trains fp32 "
                f"weights (~{defaults.BASE_PARAMS_B * 4:.1f} GB plus activations) and needs "
                f"{defaults.MPS_MIN_RAM_GB:.0f} GB.",
                hint=f"Use a Mac with {defaults.MPS_MIN_RAM_GB:.0f} GB+ unified memory or an NVIDIA GPU machine; "
                "`ftm doctor` shows the details.", next_actions=["ftm doctor"])
        tier = defaults.MPS_TIER
        reasons.append("Apple Silicon: LoRA in fp32 on MPS")
    else:
        if not smoke:
            raise FtmError("NO_GPU", "No CUDA GPU or Apple Silicon found; real training is not possible here.",
                           hint="Run `ftm doctor` for details. Only `ftm train --smoke` runs on CPU.",
                           next_actions=["ftm doctor"])
        tier = defaults.CPU_SMOKE_TIER
        reasons.append("cpu smoke tier")

    _, seq_len, batch, accum, r, alpha = tier
    effective = batch * accum
    method = "qlora" if device == "cuda" else "lora"
    precision = precision_for({**hw, "accelerator": device})

    # ---- data cap (first: the VRAM fit below compares the seq_len that will run) ---------------------------------------------------------------------------
    cap = data_seq_cap(data_stats)
    if cap is not None and cap < seq_len:
        longest = data_stats.get("max_tokens", data_stats.get("p99_tokens"))
        reasons.append(f"seq_len {seq_len} -> {cap} (longest training row is {longest} tokens)")
        seq_len = cap

    # ---- hardware fitting from the last run --------------------------------------------------
    t = last_telemetry(history, device, gpu.get("vram_total_mb") if device == "cuda" else None)
    if t is not None:
        oom = int(t.get("oom_retries") or 0)
        # CUDA: the last run's need against the VRAM free *now* (a GPU that also drives the display, or runs
        # other programs, has far less than its total); elsewhere against the device total.
        if device == "cuda" and usable > 0:
            ratio = vram_need_fraction(t, usable, os_kind) or 0.0
            slack = vram_slack_gb(os_kind)
            peaked = (f"last run needed {ratio:.0%} of the VRAM free now ({usable:.2f} GB"
                      + (f" + {slack:.1f} GB Windows frees under pressure)" if slack else ")"))
        else:
            ratio = float(t["peak_vram_mb"]) / float(t["vram_total_mb"])
            peaked = f"last run peaked at {ratio:.0%} VRAM"
        t_batch = int(t.get("batch_size") or batch)
        t_seq = int(t.get("seq_len") or seq_len)
        if oom:
            seq_len = min(seq_len, t_seq)
        if not oom and ratio > defaults.VRAM_STEP_DOWN_ABOVE and t_batch <= 1:
            # batch is already 1, so halving it changes nothing. A smaller window would have to go one
            # SEQ_LEN_ROUND step below seq_len, which is the longest row rounded up to SEQ_LEN_ROUND (or the tier
            # cap, below it): that always cuts rows, and cut-off answers teach the model to stop mid-output.
            # Keep the config and say what the user can change instead.
            longest = (data_stats or {}).get("max_tokens", (data_stats or {}).get("p99_tokens"))
            kept = (f"{peaked} at batch 1; seq_len {seq_len} is kept because a smaller window would cut training "
                    f"rows (longest {longest if longest is not None else 'unknown'} tokens)")
            if device == "cuda" and usable > 0 and ratio <= 1.0:
                # measured to fit (tight is fine: the GPU is simply used fully); shrinking the adapter would only
                # cost quality
                reasons.append(kept + ": tight but measured to fit, nothing to change")
            else:
                reasons.append(kept + f": lower lora_r (`ftm plan --change lora_r={max(4, r // 2)}`) or close "
                               "programs using VRAM")
            batch = 1
        elif oom or ratio > defaults.VRAM_STEP_DOWN_ABOVE:
            new_batch = max(1, t_batch // 2)
            reasons.append(f"{peaked} with {oom} OOM retr{'y' if oom == 1 else 'ies'}: "
                           f"batch {t_batch} -> {new_batch}" + (f", seq_len <= {t_seq}" if oom else ""))
            batch = new_batch
        elif ratio < defaults.VRAM_STEP_UP_BELOW and t_batch * 2 <= effective and seq_len <= t_seq:
            batch = t_batch * 2
            reasons.append(f"{peaked}: batch {t_batch} -> {batch}")
        else:
            batch = min(t_batch, effective)
            reasons.append(f"{peaked}: keeping batch {batch}")
        accum = max(1, effective // batch)

    cfg = TrainConfig(
        base_model=defaults.BASE_MODEL, base_revision=defaults.BASE_REVISION, method=method,
        precision=precision, seq_len=seq_len, batch_size=batch, grad_accum=accum, lora_r=r, lora_alpha=alpha,
        lora_dropout=defaults.LORA_DROPOUT, learning_rate=defaults.LEARNING_RATE, epochs=defaults.EPOCHS,
        warmup_ratio=defaults.WARMUP_RATIO, max_steps=-1, seed=defaults.SEED,
        gradient_checkpointing=device != "cpu", optim=defaults.OPTIM, device=device, reasons=reasons,
    )
    if smoke:
        cfg.max_steps, cfg.epochs = defaults.SMOKE_MAX_STEPS, 1
        reasons.append(f"smoke: max_steps={defaults.SMOKE_MAX_STEPS}")

    # ---- overrides win last -----------------------------------------------------------------
    for key, value in clean.items():
        setattr(cfg, key, value)
    if "lora_r" in clean and "lora_alpha" not in clean:
        cfg.lora_alpha = 2 * cfg.lora_r
    if "batch_size" in clean and "grad_accum" not in clean:
        cfg.grad_accum = max(1, effective // cfg.batch_size)
    if clean:
        reasons.append("overrides: " + ", ".join(f"{k}={v}" for k, v in clean.items()))
    return cfg
