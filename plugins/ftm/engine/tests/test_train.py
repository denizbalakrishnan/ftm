"""ftm.train: pure config mapping / OOM step-down / data prep tests, plus a train-venv smoke run (gpu mark)."""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from ftm import defaults, train
from ftm.paths import ENGINE_SRC, Paths
from ftm.project import Project
from ftm.util import FtmError, read_json, write_json, write_jsonl

CFG_4GB = {
    "base_model": defaults.BASE_MODEL, "base_revision": defaults.BASE_REVISION, "method": "qlora",
    "precision": "fp16", "seq_len": 1024, "batch_size": 1, "grad_accum": 16, "lora_r": 16, "lora_alpha": 32,
    "lora_dropout": 0.05, "learning_rate": 2e-4, "epochs": 2, "warmup_ratio": 0.05, "max_steps": -1,
    "seed": 42, "gradient_checkpointing": True, "optim": "adamw_torch", "device": "cuda", "reasons": [],
}

SPEC_YAML = textwrap.dedent("""\
    name: {name}
    task: "Extract payments from a short note as JSON."
    system_prompt: "You extract payments from notes. Reply with JSON only."
    output_format: json
    json_schema: {{type: object, properties: {{payments: {{type: array}}}}, required: [payments]}}
    checks:
      - {{type: json_valid}}
      - {{type: json_schema}}
    rubric:
      - id: accuracy
        description: "Payments match the note"
        anchors: {{"1": "wrong", "3": "partly right", "5": "exact"}}
        weight: 1
    acceptance_criteria:
      - {{id: AC-001, description: "Valid JSON matching the schema", verify: check, metric: check_pass_rate, threshold: 0.95}}
      - {{id: AC-002, description: "Judged quality", verify: judge, metric: quality, threshold: 0.7}}
      - {{id: AC-003, description: "Overall score", verify: judge, metric: score, threshold: 0.7}}
    """)


def payment_rows(n: int, seed: int = 0) -> list[dict]:
    """Short synthetic JSON-extraction chats (records schema §8)."""
    rng = random.Random(seed)
    names = ["Alice", "Bob", "Chen", "Dana", "Emre", "Fatima", "Goran", "Hana", "Ivan", "Jules"]
    things = ["lunch", "taxi", "concert tickets", "groceries", "rent", "coffee", "a birthday gift", "fuel"]
    cur = [("$", "USD"), ("EUR ", "EUR"), ("GBP ", "GBP")]
    forms = ["{n} paid {s}{a} for {t}.", "{s}{a} from {n} ({t})", "{n} covered {t}: {s}{a}",
             "got {s}{a} from {n} for {t}"]
    rows = []
    for i in range(n):
        items = []
        for _ in range(rng.randint(1, 3)):
            sym, code = rng.choice(cur)
            items.append({"payer": rng.choice(names), "amount": rng.randint(2, 400), "currency": code,
                          "purpose": rng.choice(things), "_s": sym})
        note = " ".join(rng.choice(forms).format(n=it["payer"], s=it["_s"], a=it["amount"], t=it["purpose"])
                        for it in items)
        answer = json.dumps({"payments": [{k: v for k, v in it.items() if k != "_s"} for it in items]})
        rows.append({"id": f"syn-r001-{i:04d}", "source": "synthetic", "meta": {},
                     "messages": [{"role": "system", "content": "You extract payments from notes. Reply with JSON only."},
                                  {"role": "user", "content": note},
                                  {"role": "assistant", "content": answer}]})
    return rows


def make_project(home: Path, name: str, rows: list[dict], rnd: int = 1) -> Paths:
    paths = Paths(home)
    pp = paths.project(name)
    pp.root.mkdir(parents=True, exist_ok=True)
    pp.spec.write_text(SPEC_YAML.format(name=name), encoding="utf-8")
    proj = Project(name=name, state="data_built", round=rnd)
    proj.save(pp)
    write_jsonl(pp.round_dir(rnd) / "train.jsonl", rows)
    return paths


# ---- config -> SFTConfig kwargs ------------------------------------------------------------------
def test_sft_kwargs_4gb_tier_fp16():
    kw = train.sft_kwargs(CFG_4GB, "out")
    assert kw["fp16"] is True and kw["bf16"] is False  # explicit: TRL would default bf16=True
    assert kw["max_length"] == 1024
    assert kw["per_device_train_batch_size"] == 1 and kw["gradient_accumulation_steps"] == 16
    assert kw["activation_checkpointing"] is True
    assert kw["activation_checkpointing_kwargs"] == {"use_reentrant": False}
    assert kw["assistant_only_loss"] is True and kw["packing"] is False
    assert kw["report_to"] == "none" and kw["save_strategy"] == "no" and kw["dataloader_num_workers"] == 0
    assert kw["optim"] == defaults.OPTIM and kw["seed"] == 42
    assert kw["num_train_epochs"] == 2.0 and kw["max_steps"] == -1
    assert kw["warmup_steps"] == pytest.approx(0.05)  # < 1 means ratio in transformers 5
    assert kw["learning_rate"] == pytest.approx(2e-4)
    assert kw["use_cpu"] is False
    assert kw["logging_steps"] == defaults.TRAIN_LOGGING_STEPS
    assert "gradient_checkpointing" not in kw  # deprecated alias in transformers 5.27


@pytest.mark.parametrize("precision,fp16,bf16", [("fp16", True, False), ("bf16", False, True), ("fp32", False, False)])
def test_precision_flags(precision, fp16, bf16):
    kw = train.sft_kwargs({**CFG_4GB, "precision": precision}, "out")
    assert (kw["fp16"], kw["bf16"]) == (fp16, bf16)


def test_compute_dtype_for_slow_fp16_gpu():
    assert train.compute_dtype_for("fp16", 0.37, 1.7) == "float32"  # GTX 1650 (measured)
    assert train.compute_dtype_for("fp16", 20.0, 4.0) == "float16"  # tensor-core GPU
    assert train.compute_dtype_for("fp16", None, None) == "float16"
    assert train.compute_dtype_for("bf16", 0.1, 10.0) == "bfloat16"
    assert train.compute_dtype_for("fp32", 1.0, 1.0) == "float32"


def test_fp32_compute_on_fp16_weights_turns_amp_off():
    kw = train.sft_kwargs({**CFG_4GB, "compute_dtype": "float32"}, "out")
    assert kw["fp16"] is False and kw["bf16"] is False
    kw = train.sft_kwargs({**CFG_4GB, "compute_dtype": "float16"}, "out")
    assert kw["fp16"] is True


def test_precision_unknown_raises():
    with pytest.raises(FtmError) as e:
        train.sft_kwargs({**CFG_4GB, "precision": "int8"}, "out")
    assert e.value.code == "BAD_CONFIG"


def test_sft_kwargs_cpu_and_max_steps():
    kw = train.sft_kwargs({**CFG_4GB, "device": "cpu", "precision": "fp32", "max_steps": 3,
                           "gradient_checkpointing": False}, "out")
    assert kw["use_cpu"] is True and kw["max_steps"] == 3 and kw["activation_checkpointing"] is False
    assert train.sft_kwargs({**CFG_4GB, "max_steps": 0}, "o")["max_steps"] == -1


def test_cfg_dict_accepts_dataclass_and_dict():
    from ftm.profile import TrainConfig
    tc = TrainConfig(**{k: v for k, v in CFG_4GB.items()})
    assert train.cfg_dict(tc)["seq_len"] == 1024
    assert train.cfg_dict(dict(CFG_4GB)) == CFG_4GB


# ---- OOM step-down --------------------------------------------------------------------------------
def test_oom_step_down_halves_seq_and_doubles_accum():
    nxt = train.oom_step_down(CFG_4GB)
    assert (nxt["seq_len"], nxt["batch_size"], nxt["grad_accum"]) == (512, 1, 32)
    assert train.oom_step_down(nxt) is None  # at MIN_SEQ_LEN with batch 1: nothing left
    assert CFG_4GB["seq_len"] == 1024  # input untouched


def test_oom_step_down_prefers_batch_and_respects_min_seq():
    nxt = train.oom_step_down({**CFG_4GB, "batch_size": 4, "grad_accum": 4, "seq_len": 2048})
    assert (nxt["seq_len"], nxt["batch_size"], nxt["grad_accum"]) == (2048, 2, 8)  # same effective batch
    nxt = train.oom_step_down({**CFG_4GB, "seq_len": 700})
    assert nxt["seq_len"] == defaults.MIN_SEQ_LEN and nxt["grad_accum"] == 32


def test_oom_chain_is_bounded_by_max_retries():
    cfg, steps = {**CFG_4GB, "seq_len": 4096}, 0
    while steps < defaults.MAX_OOM_RETRIES and (nxt := train.oom_step_down(cfg)):
        cfg, steps = nxt, steps + 1
    assert (cfg["seq_len"], cfg["grad_accum"]) == (1024, 64)


def test_is_oom_error():
    class OutOfMemoryError(RuntimeError):
        pass
    assert train.is_oom_error(OutOfMemoryError("x"))
    assert train.is_oom_error(RuntimeError("CUDA error: out of memory"))
    assert not train.is_oom_error(ValueError("out of memory"))
    assert not train.is_oom_error(RuntimeError("shape mismatch"))


# ---- small pure helpers ---------------------------------------------------------------------------
def test_nan_in_window():
    assert train.nan_in_window([[1, 2.0], [5, float("nan")]])
    assert not train.nan_in_window([[1, 2.0], [11, float("nan")]])
    assert not train.nan_in_window([[1, 2.0], [2, 1.5]])
    assert train.nan_in_window([[3, float("inf")]])


def test_percentile_len():
    assert train.percentile_len([]) == 0
    assert train.percentile_len([5]) == 5
    assert train.percentile_len(list(range(1, 101))) == 99
    assert train.percentile_len([10, 1, 7], 0.5) == 7


def test_merge_overrides_precedence():
    m = train.merge_overrides({"epochs": 3, "lora_r": 8}, {"epochs": 4, "smoke": True}, {"max_steps": 20})
    assert m == {"epochs": 4, "lora_r": 8, "max_steps": 20}
    assert train.merge_overrides(None, None, {"max_steps": None}) == {}


def test_prepare_messages_injects_system_and_strips_extras():
    rows = [{"id": "a", "messages": [{"role": "user", "content": "q", "name": "x"},
                                     {"role": "assistant", "content": "a"}]}]
    out = train.prepare_messages(rows, "SYS")
    assert out == [[{"role": "system", "content": "SYS"}, {"role": "user", "content": "q"},
                    {"role": "assistant", "content": "a"}]]
    assert train.prepare_messages(rows, "")[0][0]["role"] == "user"


@pytest.mark.parametrize("messages,needle", [
    ([{"role": "user", "content": "q"}], "last message"),
    ([{"role": "user", "content": "q"}, {"role": "assistant", "content": "  "}], "last message"),
    ([{"role": "tool", "content": "q"}, {"role": "assistant", "content": "a"}], "role"),
    ([{"role": "user", "content": "q"}, {"role": "system", "content": "s"}, {"role": "assistant", "content": "a"}],
     "system message"),
    ([], "no messages"),
])
def test_prepare_messages_rejects_bad_rows(messages, needle):
    with pytest.raises(FtmError) as e:
        train.prepare_messages([{"id": "r1", "messages": messages}])
    assert e.value.code == "BAD_DATA" and needle in e.value.message and "r1" in e.value.message


def test_load_history_reads_earlier_rounds(tmp_path):
    paths = make_project(tmp_path, "hist", payment_rows(2), rnd=3)
    pp = paths.project("hist")
    write_json(pp.round_dir(1) / "telemetry.json", {"peak_vram_mb": 3000, "vram_total_mb": 4096})
    write_json(pp.round_dir(3) / "telemetry.json", {"peak_vram_mb": 1})  # current round: excluded
    hist = train.load_history(pp, 3)
    assert hist == [{"round": 1, "peak_vram_mb": 3000, "vram_total_mb": 4096}]


def test_load_history_fills_the_longest_row_of_old_telemetry(tmp_path):
    paths = make_project(tmp_path, "hist", payment_rows(2), rnd=4)
    pp = paths.project("hist")
    write_json(pp.round_dir(1) / "telemetry.json", {"peak_vram_mb": 2618, "seq_len": 768})
    write_json(pp.round_dir(1) / "train_config.json", {"data_stats": {"max_tokens": 698}})
    write_json(pp.round_dir(2) / "telemetry.json", {"peak_vram_mb": 2618, "seq_len": 512})
    write_json(pp.round_dir(2) / "train_config.json", {"data_stats": {"max_tokens": 900}})  # truncated at 512
    write_json(pp.round_dir(3) / "telemetry.json", {"peak_vram_mb": 2618, "seq_len": 768, "max_row_tokens": 600})
    hist = train.load_history(pp, 4)
    assert [h.get("max_row_tokens") for h in hist] == [698, 512, 600]


def test_max_row_tokens():
    assert train.max_row_tokens([300, 698, 900], 768, dropped=True) == 698
    assert train.max_row_tokens([300, 698, 900], 768, dropped=False) == 768  # truncated rows fill the window
    assert train.max_row_tokens([300, 400], 768, dropped=False) == 400
    assert train.max_row_tokens([], 768, dropped=False) is None


def test_build_telemetry_has_contract_fields():
    t = train.build_telemetry(CFG_4GB, peak_vram_mb=3001.23, vram_total_mb=4096.0, train_seconds=100.0, steps=20,
                              loss_curve=[[1, 2.0], [20, 0.5]], oom_retries=1, extra={"nan_restart": False})
    for k in ("peak_vram_mb", "vram_total_mb", "train_seconds", "steps", "final_loss", "loss_curve", "oom_retries",
              "precision", "seq_len", "batch_size", "grad_accum", "lora_r", "device"):
        assert k in t
    assert t["final_loss"] == 0.5 and t["seconds_per_step"] == 5.0 and t["peak_vram_mb"] == 3001.2


def test_triton_warning():
    assert train.triton_warning("win32", "cuda", (7, 5), True)
    assert train.triton_warning("win32", "cuda", (8, 6), True) is None
    assert train.triton_warning("linux", "cuda", (7, 5), True) is None
    assert train.triton_warning("win32", "cuda", (7, 5), False) is None


def test_training_template_text_matches_chatml_structure():
    # The jinja template itself is exercised against chatml on every row by `check_template` (gpu test);
    # here: it carries the generation markers and the exact non-thinking prefix.
    t = train.TRAIN_CHAT_TEMPLATE
    assert "{%- generation %}" in t and "{%- endgeneration %}" in t
    assert repr(defaults.THINK_PREFIX)[1:-1] in t


def test_module_import_is_light():
    code = "import sys, ftm.train; print('torch' in sys.modules or 'transformers' in sys.modules)"
    env = {**os.environ, "PYTHONPATH": str(ENGINE_SRC)}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
    assert out.stdout.strip() == "False"


def test_pin_training_gpu_makes_cuda0_the_measured_gpu(monkeypatch):
    from ftm import hardware
    env: dict[str, str] = {}
    monkeypatch.setattr(hardware, "chosen_gpu_index", lambda: 1)
    assert train.pin_training_gpu(env) == 1
    assert env == {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "1"}
    env = {}
    monkeypatch.setattr(hardware, "chosen_gpu_index", lambda: None)  # Apple Silicon / CPU: leave env alone
    assert train.pin_training_gpu(env) is None and env == {}


def test_run_pins_the_gpu_before_importing_torch():
    import inspect
    src = inspect.getsource(train.run)
    assert src.index("pin_training_gpu()") < src.index("import torch")


def test_mps_out_of_memory_is_handled_like_cuda():
    import inspect
    assert train.is_oom_error(RuntimeError("MPS backend out of memory (MPS allocated: 7.9 GB)"))
    assert 'cfg["device"] in ("cuda", "mps") and is_oom_error(e)' in inspect.getsource(train._train_once)


# ---- real smoke run in the train venv -------------------------------------------------------------
def _train_python() -> Path | None:
    cand = os.environ.get("FTM_TRAIN_PYTHON")
    if cand:
        return Path(cand)
    home = os.environ.get("FTM_HOME")
    if home:
        p = Paths(Path(home)).train_python
        return p if p.exists() else None
    return None


@pytest.mark.gpu
def test_smoke_run_tiny_model(tmp_path):
    """Smoke-train the tiny Qwen3 on CPU through train.run in the train venv (FTM_TRAIN_PYTHON or FTM_HOME)."""
    py = _train_python()
    if py is None or not py.exists():
        pytest.skip("set FTM_TRAIN_PYTHON or FTM_HOME to a home with a train venv")
    rows = payment_rows(8, seed=1)
    rows.append({"id": "multi", "source": "synthetic", "meta": {}, "messages": [
        {"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"},
        {"role": "user", "content": "Bob paid $5 for coffee."},
        {"role": "assistant", "content": '{"payments": [{"payer": "Bob", "amount": 5}]}'}]})
    paths = make_project(tmp_path / "home", "smoke", rows)
    script = textwrap.dedent("""
        import json, sys
        from pathlib import Path
        from ftm import train
        from ftm.jobs import JobContext
        from ftm.paths import Paths
        paths = Paths(Path(sys.argv[1]))
        res = train.run(JobContext(None), paths, paths.project("smoke"), 1, {"smoke": True, "max_steps": 2})
        print("RESULT " + json.dumps(res))
    """)
    env = {**os.environ, "PYTHONPATH": str(ENGINE_SRC), "HF_HUB_DISABLE_TELEMETRY": "1",
           "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.run([str(py), "-c", script, str(paths.home)], check=False, capture_output=True, text=True, env=env,
                          timeout=900, encoding="utf-8")
    assert proc.returncode == 0, proc.stderr[-4000:]
    res = json.loads(proc.stdout.split("RESULT ", 1)[1])
    rd = paths.project("smoke").round_dir(1)
    assert res["steps"] == 2
    assert (rd / "adapter" / "adapter_config.json").exists()
    assert (rd / "adapter" / "adapter_model.safetensors").exists()
    tele = read_json(rd / "telemetry.json")
    assert tele["device"] == "cpu" and tele["precision"] == "fp32" and tele["steps"] == 2
    assert len(tele["loss_curve"]) == 2 and tele["final_loss"] > 0
    cfg = read_json(rd / "train_config.json")
    assert cfg["base_model"] == defaults.SMOKE_MODEL and cfg["max_steps"] == 2
    assert not (rd / ".trainer").exists()


# ---- Ollama VRAM release before the VRAM check ------------------------------------------------------
class _FakeOllama:
    def __init__(self, models, fail=None):
        self.models, self.fail, self.unloaded = list(models), fail, []

    def ps(self):
        if self.fail:
            raise FtmError(self.fail, "down")
        return list(self.models)

    def unload(self, name):
        self.unloaded.append(name)
        self.models = [m for m in self.models if m["name"] != name]
        return True


class _Ctx:
    def __init__(self):
        self.lines = []

    def log(self, msg):
        self.lines.append(msg)

    def progress(self, *a, **k):
        pass


def test_ftm_models_in_vram_only_ours_and_only_resident():
    ps = [{"name": "ftm-notes:r001", "size_vram": 2_000_000_000}, {"name": "llama3:8b", "size_vram": 5},
          {"model": "ftm-notes:latest", "size_vram": 0}]
    assert train.ftm_models_in_vram(ps) == ["ftm-notes:r001"]


def test_release_ollama_vram_unloads_ftm_models_only():
    client = _FakeOllama([{"name": "ftm-a:r002", "size_vram": 10}, {"name": "qwen3:8b", "size_vram": 10}])
    ctx = _Ctx()
    assert train.release_ollama_vram(ctx, client, wait_s=1) == ["ftm-a:r002"]
    assert client.unloaded == ["ftm-a:r002"] and any("unloaded" in m for m in ctx.lines)


def test_release_ollama_vram_tolerates_ollama_down():
    ctx = _Ctx()
    assert train.release_ollama_vram(ctx, _FakeOllama([], fail="OLLAMA_DOWN"), wait_s=1) == []
    assert any("OLLAMA_DOWN" in m for m in ctx.lines)


def test_fit_rows_drops_overlong_rows_instead_of_truncating():
    convs = [["a"], ["b"], ["c"], ["d"]]
    kept, dropped = train.fit_rows(convs, [100, 900, 300, 1200], 1024)
    assert kept == [["a"], ["b"], ["c"]] and dropped == 1


def test_fit_rows_keeps_all_when_most_rows_are_too_long():
    convs = [["a"], ["b"], ["c"]]
    kept, dropped = train.fit_rows(convs, [2000, 2000, 10], 512)
    assert kept == convs and dropped == 0
