import json

import pytest

from ftm import defaults
from ftm.profile import (
    OVERRIDE_KEYS,
    TrainConfig,
    data_seq_cap,
    last_telemetry,
    precision_for,
    resolve_train_config,
    tier_for,
    validate_overrides,
)
from ftm.util import FtmError


def cuda(usable: float, cc: str | None = "7.5", total_mb: int = 4096) -> dict:
    return {"accelerator": "cuda", "usable_vram_gb": usable, "compute_capability": cc,
            "gpu": {"name": "GPU", "vram_total_mb": total_mb, "vram_used_mb": 0}}


MPS = {"accelerator": "mps", "usable_vram_gb": 19.2, "compute_capability": None, "gpu": None, "ram_gb": 32.0}
CPU = {"accelerator": "cpu", "usable_vram_gb": 0.0, "compute_capability": None, "gpu": None}


def tel(peak: int, total: int = 4096, batch: int = 1, seq: int = 1024, oom: int = 0, device: str = "cuda") -> dict:
    return {"peak_vram_mb": peak, "vram_total_mb": total, "batch_size": batch, "grad_accum": 16 // batch,
            "seq_len": seq, "oom_retries": oom, "device": device}


# ---- tiers & precision ------------------------------------------------------------------------
@pytest.mark.parametrize("usable,seq,batch,accum,r,alpha", [
    (3.0, 1024, 1, 16, 16, 32),
    (3.5, 1024, 1, 16, 16, 32),
    (5.0, 2048, 1, 16, 16, 32),
    (8.9, 2048, 1, 16, 16, 32),
    (9.0, 2048, 2, 8, 32, 64),
    (16.9, 2048, 2, 8, 32, 64),
    (17.0, 4096, 2, 8, 64, 128),
    (80.0, 4096, 2, 8, 64, 128),
])
def test_cuda_tiers(usable, seq, batch, accum, r, alpha):
    cfg = resolve_train_config(cuda(usable, total_mb=int(usable * 1024) + 512), [], {})
    assert (cfg.seq_len, cfg.batch_size, cfg.grad_accum, cfg.lora_r, cfg.lora_alpha) == (seq, batch, accum, r, alpha)
    assert cfg.method == "qlora" and cfg.device == "cuda" and cfg.max_steps == -1
    assert cfg.gradient_checkpointing is True
    assert cfg.base_model == defaults.BASE_MODEL and cfg.base_revision == defaults.BASE_REVISION


def test_tier_for_below_min():
    assert tier_for(2.99) is None
    assert tier_for(3.0)[0] == 3.0


@pytest.mark.parametrize("cc,expected", [("7.5", "fp16"), ("6.1", "fp16"), ("8.0", "bf16"), ("8.6", "bf16"),
                                         ("12.0", "bf16"), (None, "fp16"), ("garbage", "fp16")])
def test_precision_rule(cc, expected):
    assert precision_for(cuda(4.0, cc)) == expected
    assert resolve_train_config(cuda(4.0, cc), [], {}).precision == expected


def test_mps_and_cpu():
    cfg = resolve_train_config(MPS, [], {})
    assert (cfg.method, cfg.precision, cfg.device) == ("lora", "fp32", "mps")
    assert (cfg.seq_len, cfg.batch_size, cfg.grad_accum, cfg.lora_r) == defaults.MPS_TIER[1:5]
    with pytest.raises(FtmError) as e:
        resolve_train_config(CPU, [], {})
    assert e.value.code == "NO_GPU"
    cfg = resolve_train_config(CPU, [], {}, smoke=True)
    assert (cfg.method, cfg.precision, cfg.device) == ("lora", "fp32", "cpu")
    assert cfg.seq_len == defaults.CPU_SMOKE_TIER[1] and cfg.gradient_checkpointing is False
    assert cfg.max_steps == defaults.SMOKE_MAX_STEPS and cfg.epochs == 1


def test_low_vram_refuses_and_smoke_falls_back_to_cpu():
    with pytest.raises(FtmError) as e:
        resolve_train_config(cuda(0.55), [], {})
    assert e.value.code == "LOW_VRAM" and e.value.retryable
    cfg = resolve_train_config(cuda(0.55), [], {}, smoke=True)
    assert cfg.device == "cpu" and cfg.method == "lora" and cfg.precision == "fp32"


def test_smoke_on_cuda_keeps_gpu():
    cfg = resolve_train_config(cuda(3.5), [], {}, smoke=True)
    assert cfg.device == "cuda" and cfg.max_steps == defaults.SMOKE_MAX_STEPS


# ---- hardware fitting -----------------------------------------------------------------------------
def test_step_up_when_vram_underused():
    cfg = resolve_train_config(cuda(3.5), [tel(peak=2000)], {})
    assert (cfg.batch_size, cfg.grad_accum) == (2, 8)
    assert any("batch 1 -> 2" in r for r in cfg.reasons)


def test_step_up_is_capped_by_effective_batch():
    cfg = resolve_train_config(cuda(3.5), [tel(peak=1000, batch=16)], {})
    assert (cfg.batch_size, cfg.grad_accum) == (16, 1)


def test_no_step_up_when_seq_grows():
    cfg = resolve_train_config(cuda(3.5), [tel(peak=2000, seq=512)], {})
    assert (cfg.batch_size, cfg.grad_accum) == (1, 16)


def test_step_down_when_vram_near_full():
    cfg = resolve_train_config(cuda(6.0, total_mb=8192), [tel(peak=7900, total=8192, batch=2, seq=2048)], {})
    assert (cfg.batch_size, cfg.grad_accum) == (1, 16)


def test_oom_steps_down_and_keeps_reduced_seq():
    cfg = resolve_train_config(cuda(6.0, total_mb=8192), [tel(peak=6000, total=8192, batch=2, seq=1024, oom=1)], {})
    assert (cfg.batch_size, cfg.grad_accum, cfg.seq_len) == (1, 16, 1024)
    assert any("OOM" in r for r in cfg.reasons)


def test_middle_ratio_keeps_batch():
    cfg = resolve_train_config(cuda(6.0, total_mb=8192), [tel(peak=6500, total=8192, batch=2, seq=2048)], {})
    assert (cfg.batch_size, cfg.grad_accum) == (2, 8)


def test_history_uses_last_entry_and_wrapped_form():
    hist = [tel(peak=4000, batch=1), {"round": 2, "telemetry": tel(peak=1500, batch=1)}]
    cfg = resolve_train_config(cuda(3.5), hist, {})
    assert cfg.batch_size == 2
    assert last_telemetry([{"round": 1}, "junk", tel(peak=1)], "cuda", 4096)["peak_vram_mb"] == 1


def test_history_ignored_for_other_device_or_gpu():
    assert last_telemetry([tel(peak=1000, device="mps")], "cuda", 4096) is None
    assert last_telemetry([tel(peak=1000, total=24576)], "cuda", 4096) is None
    assert last_telemetry([], "cuda", 4096) is None
    assert last_telemetry(None, "cuda", 4096) is None
    cfg = resolve_train_config(cuda(3.5), [tel(peak=1000, total=24576, batch=8)], {})
    assert cfg.batch_size == 1


# ---- data cap ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("p99,expected", [(None, None), (100, 512), (512, 512), (513, 768), (700, 768),
                                          (1900, 2048)])
def test_data_seq_cap(p99, expected):
    assert data_seq_cap({"p99_tokens": p99} if p99 is not None else {}) == expected
    assert data_seq_cap(None) is None


def test_seq_len_capped_by_data_never_raised():
    assert resolve_train_config(cuda(10.0, total_mb=12288), [], {}, {"p99_tokens": 300}).seq_len == 512
    assert resolve_train_config(cuda(3.5), [], {}, {"p99_tokens": 5000}).seq_len == 1024


# ---- overrides -----------------------------------------------------------------------------------------
def test_overrides_win_last():
    cfg = resolve_train_config(cuda(3.5), [], {"epochs": 3, "learning_rate": 1e-4, "seq_len": 768,
                                               "gradient_checkpointing": "false", "smoke": False})
    assert cfg.epochs == 3 and cfg.learning_rate == 1e-4 and cfg.seq_len == 768
    assert cfg.gradient_checkpointing is False
    assert any(r.startswith("overrides:") for r in cfg.reasons)


def test_override_lora_r_sets_alpha_and_batch_keeps_effective():
    cfg = resolve_train_config(cuda(3.5), [], {"lora_r": 32, "batch_size": 4})
    assert cfg.lora_r == 32 and cfg.lora_alpha == 64
    assert cfg.batch_size == 4 and cfg.grad_accum == 4
    cfg = resolve_train_config(cuda(3.5), [], {"lora_r": 32, "lora_alpha": 16, "batch_size": 4, "grad_accum": 2})
    assert cfg.lora_alpha == 16 and cfg.grad_accum == 2


def test_override_int_from_float_string():
    assert validate_overrides({"epochs": "3", "learning_rate": "5e-5", "max_steps": -1}) == \
        {"epochs": 3, "learning_rate": 5e-5, "max_steps": -1}


@pytest.mark.parametrize("bad", [
    {"nonsense": 1}, {"device": "cpu"}, {"method": "lora"}, {"base_model": "x"},
    {"epochs": 0}, {"epochs": 2.5}, {"epochs": True}, {"learning_rate": 0.5}, {"learning_rate": "fast"},
    {"seq_len": 64}, {"seq_len": 100000}, {"max_steps": 0}, {"optim": "lion"}, {"precision": "fp8"},
    {"gradient_checkpointing": "maybe"}, {"lora_dropout": 0.9}, {"optim": 3},
])
def test_bad_overrides(bad):
    with pytest.raises(FtmError) as e:
        resolve_train_config(cuda(3.5), [], bad)
    assert e.value.code == "BAD_OVERRIDE" and e.value.hint


def test_precision_override_checked_against_device():
    with pytest.raises(FtmError):
        resolve_train_config(cuda(3.5, "7.5"), [], {"precision": "bf16"})
    assert resolve_train_config(cuda(3.5, "8.6"), [], {"precision": "bf16"}).precision == "bf16"
    assert resolve_train_config(cuda(3.5, "8.6"), [], {"precision": "fp32"}).precision == "fp32"
    with pytest.raises(FtmError):
        resolve_train_config(CPU, [], {"precision": "fp16"}, smoke=True)
    # without hardware only the value set is checked
    assert validate_overrides({"precision": "bf16"}) == {"precision": "bf16"}


def test_unknown_key_hint_lists_allowed():
    with pytest.raises(FtmError) as e:
        validate_overrides({"lr": 1e-4})
    for k in OVERRIDE_KEYS:
        assert k in e.value.hint


def test_config_is_json_serialisable_with_contract_fields():
    cfg = resolve_train_config(cuda(3.5), [], {})
    d = cfg.to_dict()
    json.dumps(d)
    for f in ("base_model", "base_revision", "method", "precision", "seq_len", "batch_size", "grad_accum",
              "lora_r", "lora_alpha", "lora_dropout", "learning_rate", "epochs", "warmup_ratio", "max_steps",
              "seed", "gradient_checkpointing", "optim", "device"):
        assert f in d
    assert TrainConfig(**d) == cfg


def test_mps_rejects_half_precision_overrides():
    for p in ("fp16", "bf16"):
        with pytest.raises(FtmError) as e:
            resolve_train_config(MPS, [], {"precision": p})
        assert e.value.code == "BAD_OVERRIDE"
    assert resolve_train_config(MPS, [], {"precision": "fp32"}).precision == "fp32"


def test_data_seq_cap_uses_the_longest_row_not_p99():
    from ftm.profile import data_seq_cap
    # a p99 of 700 alone would give 768 and cut the longest rows; the max decides
    assert data_seq_cap({"p99_tokens": 700, "max_tokens": 800}) == 1024
    assert data_seq_cap({"p99_tokens": 700, "max_tokens": 760}) == 768


def test_step_up_compares_the_data_capped_seq_len():
    # the GTX 1650 round-2 case: last run 64% VRAM at seq 768 (data-capped), same data length now
    cfg = resolve_train_config(cuda(3.3), [tel(peak=2618, seq=768)], {}, {"p99_tokens": 682, "max_tokens": 698})
    assert cfg.seq_len == 768
    assert (cfg.batch_size, cfg.grad_accum) == (2, 8)


# ---- review fixes ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("tier", defaults.VRAM_TIERS)
def test_tier_logits_fit_without_fused_cross_entropy(tier):
    # no fused/chunked CE (use_kernels=False): fp32 logits = batch * seq * vocab * 4 bytes must stay well under
    # the tier's minimum VRAM, and the effective batch stays 16
    min_gb, seq, batch, accum, _, _ = tier
    logits_gib = batch * seq * defaults.BASE_VOCAB_SIZE * 4 / 1024**3
    assert logits_gib <= defaults.MAX_LOGITS_VRAM_SHARE * min_gb, (tier, round(logits_gib, 2))
    assert batch * accum == 16


def test_mps_needs_enough_unified_memory():
    with pytest.raises(FtmError) as e:
        resolve_train_config({**MPS, "ram_gb": 8.0, "usable_vram_gb": 4.8}, [], {})
    assert e.value.code == "LOW_UNIFIED_MEMORY" and "8.1 GB" in e.value.message and "16 GB" in e.value.message
    with pytest.raises(FtmError):
        resolve_train_config({**MPS, "ram_gb": None}, [], {})
    assert resolve_train_config({**MPS, "ram_gb": 16.0}, [], {}).device == "mps"
    assert resolve_train_config({**MPS, "ram_gb": 8.0}, [], {}, smoke=True).device == "mps"  # smoke runs on CPU


def test_batch1_over_budget_keeps_config_and_explains():
    # 5-9 GB card already at batch 1, peaked at 95% without an OOM (e.g. Windows spilled to shared memory):
    # seq_len is the longest row rounded up to SEQ_LEN_ROUND, so a smaller window would cut rows
    hist = [tel(peak=7800, total=8192, batch=1, seq=2048)]
    cfg = resolve_train_config(cuda(6.0, total_mb=8192), hist, {}, {"max_tokens": 1900})
    assert (cfg.batch_size, cfg.grad_accum, cfg.seq_len) == (1, 16, 2048)
    msg = next(r for r in cfg.reasons if "peaked" in r)
    assert "lora_r" in msg and "VRAM" in msg and "1900" in msg and "batch 1 -> 1" not in msg
    # spill past 100% on the 4 GB tier at the minimum window
    cfg = resolve_train_config(cuda(3.3), [tel(peak=4300, seq=512)], {}, {"max_tokens": 400})
    assert (cfg.batch_size, cfg.seq_len) == (1, 512)
    assert any("lora_r=8" in r for r in cfg.reasons)
    # batch > 1 still halves the batch as before
    cfg = resolve_train_config(cuda(6.0, total_mb=8192), [tel(peak=7900, total=8192, batch=2, seq=2048)], {})
    assert any("batch 2 -> 1" in r for r in cfg.reasons)
