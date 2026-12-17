"""ftm.export: pure planning/selection helpers and the run() orchestration with fake tools + Ollama."""

from __future__ import annotations

import json
import subprocess
import sys
from collections import namedtuple
from pathlib import Path
from typing import Any, ClassVar

import pytest
import yaml

from ftm import chatml, defaults, export
from ftm.jobs import JobContext
from ftm.paths import Paths
from ftm.project import Project
from ftm.util import FtmError, read_json

GB = 1024**3
SPEC = {
    "name": "exp",
    "task": "Extract payments from a note as JSON.",
    "system_prompt": "You extract payments. Reply with JSON only.",
    "output_format": "json",
    "checks": [{"type": "json_valid"}],
    "generation": {"temperature": 0.1, "max_tokens": 256, "num_ctx": 2048},
    "targets": {"min_tokens_per_sec": 20},
    "acceptance_criteria": [
        {"id": "AC-001", "description": "valid JSON", "verify": "check", "metric": "check_pass_rate",
         "threshold": 0.9},
        {"id": "AC-002", "description": "valid JSON (check)", "verify": "check", "metric": "check:json_valid",
         "threshold": 0.9},
        {"id": "AC-003", "description": "overall", "verify": "check", "metric": "check_pass_rate",
         "threshold": 0.8},
    ],
}


# ---- import hygiene ---------------------------------------------------------------------------
def test_import_does_not_load_torch():
    code = "import sys, ftm.export, ftm.ollama; print('torch' in sys.modules, 'transformers' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["False", "False"]


# ---- disk planning ------------------------------------------------------------------------------
def test_quant_bytes():
    assert export.quant_bytes(16 * GB, "Q8_0") == int(8.5 * GB)
    assert export.quant_bytes(16 * GB, "q4_k_m") == int(4.9 * GB)
    with pytest.raises(FtmError) as e:
        export.quant_bytes(GB, "Q3_XYZ")
    assert e.value.code == "BAD_QUANT"


def test_disk_plan_with_quantizer_adapter():
    base = 4 * GB
    plan = export.disk_plan(base, base_only=False, ladder=["Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M"], has_quantizer=True)
    q8, q6 = export.quant_bytes(base, "Q8_0"), export.quant_bytes(base, "Q6_K")
    # convert: merged + bf16 gguf; quantize: bf16 + Q6 file + Q6 blob + Q8 blob kept as best-so-far
    assert plan["phases"]["convert"] == 2 * base
    assert plan["phases"]["quantize"] == base + 2 * q6 + q8
    assert plan["peak_bytes"] == max(2 * base, base + 2 * q6 + q8)
    assert plan["need_bytes"] == plan["peak_bytes"] + int(defaults.DISK_RESERVE_GB * GB)


def test_disk_plan_base_only_and_no_quantizer():
    base = 4 * GB
    q8 = export.quant_bytes(base, "Q8_0")
    p0 = export.disk_plan(base, base_only=True, ladder=["Q8_0"], has_quantizer=True)
    assert p0["phases"] == {"convert": base, "quantize": base + 2 * q8}
    p1 = export.disk_plan(base, base_only=False, ladder=["Q8_0"], has_quantizer=False)
    assert p1["phases"] == {"convert": base + q8, "create": 2 * q8}
    p2 = export.disk_plan(base, base_only=True, ladder=[], has_quantizer=False)
    assert p2["peak_bytes"] == 2 * q8


def test_check_disk():
    plan = {"need_bytes": 10 * GB, "peak_bytes": 7 * GB}
    export.check_disk(10 * GB, plan)
    with pytest.raises(FtmError) as e:
        export.check_disk(9 * GB, plan)
    assert e.value.code == "DISK" and "ftm prune" in e.value.hint and "10.0 GB" in e.value.message


# ---- quant selection ----------------------------------------------------------------------------
def cand(q: str, tps: float, gpu: bool = True, error: str | None = None) -> dict[str, Any]:
    c = {"quant": q, "model": f"m-{q}", "tokens_per_sec": tps, "fully_on_gpu": gpu}
    if error:
        c["error"] = error
    return c


def walk(results: dict[str, dict], min_tps=20.0, require_gpu=True, bench_all=False,
         ladder=("Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M")):
    tried, dropped = [], []

    def evaluate(q):
        tried.append(q)
        return results[q]
    _, chosen, met = export.walk_ladder(list(ladder), evaluate, lambda c: dropped.append(c["quant"]),
                                            min_tps, require_gpu, bench_all)
    return tried, dropped, chosen and chosen["quant"], met


def test_qualifies():
    assert export.qualifies(cand("Q8_0", 25), 20, True)
    assert not export.qualifies(cand("Q8_0", 19.9), 20, True)
    assert not export.qualifies(cand("Q8_0", 50, gpu=False), 20, True)
    assert export.qualifies(cand("Q8_0", 50, gpu=False), 20, False)  # CPU-only machine: speed only
    assert not export.qualifies(cand("Q8_0", 50, error="boom"), 20, False)


def test_first_quant_qualifies_stops_early():
    res = {"Q8_0": cand("Q8_0", 30)}
    assert walk(res) == (["Q8_0"], [], "Q8_0", True)


def test_highest_precision_that_qualifies_wins():
    res = {"Q8_0": cand("Q8_0", 18), "Q6_K": cand("Q6_K", 22), "Q5_K_M": cand("Q5_K_M", 40)}
    tried, dropped, chosen, met = walk(res)
    assert (tried, chosen, met) == (["Q8_0", "Q6_K"], "Q6_K", True)
    assert dropped == ["Q8_0"]  # best-so-far released once something qualifies


def test_gpu_requirement():
    res = {"Q8_0": cand("Q8_0", 30, gpu=False), "Q6_K": cand("Q6_K", 25, gpu=True)}
    assert walk(res)[2:] == ("Q6_K", True)
    assert walk(res, require_gpu=False)[2:] == ("Q8_0", True)


def test_none_qualifies_keeps_fastest_and_flags():
    res = {"Q8_0": cand("Q8_0", 10), "Q6_K": cand("Q6_K", 14), "Q5_K_M": cand("Q5_K_M", 12),
           "Q4_K_M": cand("Q4_K_M", 13, error="oom")}
    tried, dropped, chosen, met = walk(res)
    assert tried == ["Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M"]
    assert (chosen, met) == ("Q6_K", False)
    assert sorted(dropped) == ["Q4_K_M", "Q5_K_M", "Q8_0"]  # only the chosen one survives


def test_all_errors_choose_nothing():
    res = {q: cand(q, 0, error="boom") for q in ("Q8_0", "Q6_K")}
    assert walk(res, ladder=("Q8_0", "Q6_K"))[2:] == (None, False)


def test_bench_all_measures_everything_without_changing_choice():
    res = {"Q8_0": cand("Q8_0", 18), "Q6_K": cand("Q6_K", 22), "Q5_K_M": cand("Q5_K_M", 30),
           "Q4_K_M": cand("Q4_K_M", 35)}
    tried, dropped, chosen, met = walk(res, bench_all=True)
    assert tried == ["Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M"] and (chosen, met) == ("Q6_K", True)
    assert sorted(dropped) == ["Q4_K_M", "Q5_K_M", "Q8_0"]


# ---- commands / files ---------------------------------------------------------------------------------
def test_commands_and_env(tmp_path):
    conv = tmp_path / "llama.cpp-b1"
    cmd = export.converter_command(Path("py"), conv, tmp_path / "src", tmp_path / "o.gguf", "bf16")
    assert cmd == ["py", str(conv / "convert_hf_to_gguf.py"), str(tmp_path / "src"), "--outtype", "bf16",
                   "--outfile", str(tmp_path / "o.gguf")]
    env = export.converter_env(conv, {"PYTHONPATH": "x"})
    assert env["PYTHONPATH"].split(__import__("os").pathsep) == [str(conv / "gguf-py"), "x"]
    assert export.converter_env(conv, {})["PYTHONPATH"] == str(conv / "gguf-py")
    assert export.quantize_command("q", Path("a"), Path("b"), "Q6_K") == ["q", "a", "b", "Q6_K"]
    assert export.temp_model_name("ftm-x:r001", "Q5_K_M") == "ftm-x:r001-tmp-q5_k_m"


def test_write_modelfile_uses_chatml(tmp_path):
    from ftm.spec import parse_spec_text
    spec = parse_spec_text(yaml.safe_dump(SPEC))
    mf = export.write_modelfile(tmp_path, "model-Q8_0.gguf", spec, suffix="-Q8_0")
    text = mf.read_text(encoding="utf-8")
    assert mf.name == "Modelfile-Q8_0"
    assert text == chatml.modelfile_text("model-Q8_0.gguf", spec)
    assert text.startswith("FROM ./model-Q8_0.gguf\n") and chatml.OLLAMA_TEMPLATE in text
    assert 'SYSTEM """You extract payments. Reply with JSON only."""' in text
    assert "PARAMETER num_ctx 2048" in text and "PARAMETER temperature 0.1" in text
    with pytest.raises(FtmError):
        export.write_modelfile(tmp_path, "sub/model.gguf", spec)


def test_copy_tokenizer_files(tmp_path):
    src, dst = tmp_path / "s", tmp_path / "d"
    src.mkdir()
    dst.mkdir()
    for n in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "config.json"):
        (src / n).write_text(n)
    assert export.copy_tokenizer_files(src, dst) == ["tokenizer.json", "tokenizer_config.json", "vocab.json",
                                                     "merges.txt"]
    assert (dst / "merges.txt").read_text() == "merges.txt" and not (dst / "config.json").exists()
    with pytest.raises(FtmError) as e:
        export.copy_tokenizer_files(dst / "nope", dst)
    assert e.value.code == "NO_TOKENIZER"


CONVERSATIONS = [
    [{"role": "user", "content": "hi"}],
    [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Paid Bob $40."}],
    [{"role": "system", "content": "S"}, {"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
     {"role": "user", "content": "c"}],
]


def test_gguf_chat_template_is_train_template_without_loss_markers():
    from ftm.train import TRAIN_CHAT_TEMPLATE
    assert "{%- generation %}" in TRAIN_CHAT_TEMPLATE  # if this changes, GGUF_CHAT_TEMPLATE must follow
    assert "generation %}" not in export.GGUF_CHAT_TEMPLATE
    assert "<think>\\n\\n</think>\\n\\n" in export.GGUF_CHAT_TEMPLATE


def test_gguf_chat_template_renders_like_chatml():
    jinja2 = pytest.importorskip("jinja2")  # train venv only
    tpl = jinja2.Environment().from_string(export.GGUF_CHAT_TEMPLATE)
    for msgs in CONVERSATIONS:
        # Ollama passes enable_thinking; the ftm template must ignore it (always non-thinking)
        for think in (True, False):
            assert tpl.render(messages=msgs, add_generation_prompt=True, enable_thinking=think) == \
                chatml.render_prompt(msgs)
        full = [*msgs, {"role": "assistant", "content": "ok"}]
        assert tpl.render(messages=full, add_generation_prompt=False) == chatml.render_prompt(full, False)


def test_write_chat_template(tmp_path):
    (tmp_path / "chat_template.json").write_text("{}")
    (tmp_path / "additional_chat_templates").mkdir()
    p = export.write_chat_template(tmp_path)
    assert p.read_text(encoding="utf-8") == export.GGUF_CHAT_TEMPLATE
    assert not (tmp_path / "chat_template.json").exists() and not (tmp_path / "additional_chat_templates").exists()


def test_stage_base_links_weights_and_never_touches_snapshot(tmp_path):
    snap, stage = tmp_path / "snap", tmp_path / "stage"
    snap.mkdir()
    for n in ("config.json", "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json",
              "README.md"):
        (snap / n).write_text(n)
    (snap / "model-00001-of-00001.safetensors").write_bytes(b"w" * 100)
    info = export.stage_base(snap, stage, lambda: 10**12)
    assert sorted(p.name for p in stage.iterdir()) == [
        "chat_template.jinja", "config.json", "model-00001-of-00001.safetensors", "model.safetensors.index.json",
        "tokenizer.json", "tokenizer_config.json"]
    assert info["staged_copied_bytes"] == 0  # hardlinked on the same volume
    assert sorted(p.name for p in snap.iterdir()) == [
        "README.md", "config.json", "model-00001-of-00001.safetensors", "model.safetensors.index.json",
        "tokenizer.json", "tokenizer_config.json"]
    export._rmtree(stage)
    assert (snap / "model-00001-of-00001.safetensors").read_bytes() == b"w" * 100


def test_stage_base_copy_fallback(tmp_path, monkeypatch):
    snap = tmp_path / "snap"
    snap.mkdir()
    for n in ("config.json", "tokenizer.json"):
        (snap / n).write_text(n)
    (snap / "model.safetensors").write_bytes(b"w" * 100)

    def no_link(src, dst):
        raise OSError("cross-device link")
    monkeypatch.setattr(export.os, "link", no_link)
    assert export.stage_base(snap, tmp_path / "s1", lambda: 10**12)["staged_copied_bytes"] == 111  # shard + config.json
    with pytest.raises(FtmError) as e:
        export.stage_base(snap, tmp_path / "s2", lambda: 0)
    assert e.value.code == "DISK"


def test_min_tokens_per_sec():
    class S:
        targets: ClassVar[dict] = {"min_tokens_per_sec": 7}
    assert export.min_tokens_per_sec(S()) == 7.0
    assert export.min_tokens_per_sec(object()) == defaults.MIN_TOKENS_PER_SEC


# ---- run() with fakes ------------------------------------------------------------------------------
class FakeClient:
    url = "http://fake:11434"

    def __init__(self, speeds: dict[str, float], fail_create: str | None = None):
        self.speeds = speeds
        self.fail_create = fail_create
        self.models: set[str] = set()
        self.calls: list[tuple] = []

    def version(self) -> str:
        return "0.40.22"

    def create_model(self, name, modelfile, exe=None):
        self.calls.append(("create", name, Path(modelfile).read_text(encoding="utf-8").splitlines()[0]))
        if self.fail_create and name.endswith(self.fail_create):
            raise FtmError("OLLAMA_CREATE", "boom", retryable=True)
        self.models.add(name)

    def bench(self, name):
        q = name.rsplit("-", 1)[-1].upper()
        return {"tokens_per_sec": self.speeds[q], "fully_on_gpu": True, "size": 5, "size_vram": 5, "runs": []}

    def unload(self, name):
        return name in self.models

    def delete(self, name):
        self.calls.append(("delete", name))
        existed = name in self.models
        self.models.discard(name)
        return existed

    def copy(self, src, dst):
        self.calls.append(("copy", src, dst))
        self.models.add(dst)


@pytest.fixture
def home(tmp_path, monkeypatch):
    paths = Paths(tmp_path / "home")
    pp = paths.project("exp")
    pp.root.mkdir(parents=True)
    pp.spec.write_text(yaml.safe_dump(SPEC, sort_keys=False), encoding="utf-8")
    Project(name="exp", state="exporting", round=1).save(pp)
    snap = export.snapshot_dir(paths, defaults.BASE_MODEL, defaults.BASE_REVISION)
    snap.mkdir(parents=True)
    for n in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        (snap / n).write_text("{}")
    (snap / "model.safetensors").write_bytes(b"\0" * 4096)
    adapter = pp.round_dir(1) / "adapter"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text("{}")
    pp.round_dir(0).mkdir(parents=True)

    tools: list[list[str]] = []

    def fake_tool(ctx, argv, step, total, label, code, hint, env=None, cwd=None):
        tools.append(argv)
        if "--outfile" in argv:  # converter: the source dir must carry the ftm chat template
            assert (Path(argv[2]) / "chat_template.jinja").read_text(encoding="utf-8") == export.GGUF_CHAT_TEMPLATE
        out = Path(argv[argv.index("--outfile") + 1]) if "--outfile" in argv else Path(argv[2])
        out.write_bytes(b"\1" * 1000)
        return ""

    def fake_merge(base_dir, adapter_dir, out_dir, log):
        out_dir.mkdir(parents=True)
        (out_dir / "model.safetensors").write_bytes(b"\2" * 4096)
        return {"merge_seconds": 0.1}

    conv = paths.llama_cpp_dir("b13085")
    monkeypatch.setattr(export, "_run_tool", fake_tool)
    monkeypatch.setattr(export, "merge_adapter", fake_merge)
    monkeypatch.setattr("ftm.setup_env.ensure_converter", lambda paths, tag, log=None: conv)
    monkeypatch.setattr("ftm.ollama.find_ollama_exe", lambda: Path("ollama"))
    monkeypatch.setattr("ftm.ollama.find_quantizer", lambda: Path("llama-quantize"))
    monkeypatch.setattr("ftm.ollama.llama_cpp_tag", lambda version, paths=None: "b13085")
    monkeypatch.setattr("ftm.hardware.query_nvidia", lambda: ([{"name": "GPU"}], None))
    return paths, pp, tools


def test_run_adapter_picks_first_fast_quant_and_cleans_up(home):
    paths, pp, tools = home
    client = FakeClient({"Q8_0": 12.0, "Q6_K": 21.0, "Q5_K_M": 30.0, "Q4_K_M": 40.0})
    res = export.run(JobContext(None), paths, pp, 1, {"base_only": False}, client=client)
    assert res["ollama_model"] == "ftm-exp:r001" and res["chosen_quant"] == "Q6_K" and res["met_target"]
    assert client.models == {"ftm-exp:r001"}  # temps removed, final kept
    assert ("copy", "ftm-exp:r001-tmp-q6_k", "ftm-exp:r001") in client.calls
    assert [c[2] for c in client.calls if c[0] == "create"] == ["FROM ./model-Q8_0.gguf", "FROM ./model-Q6_K.gguf"]
    # converter ran on the merged dir with bf16, then one quantize per tried quant
    assert tools[0][2].endswith(str(Path("export_tmp") / "merged")) and tools[0][4] == "bf16"
    assert [t[3] for t in tools[1:]] == ["Q8_0", "Q6_K"]
    rd = pp.round_dir(1)
    assert not (rd / "export_tmp").exists()
    rec = read_json(rd / "export.json")
    assert rec["chosen_quant"] == "Q6_K" and rec["llama_cpp_tag"] == "b13085" and rec["gguf_bf16_bytes"] == 1000
    assert [c["quant"] for c in rec["candidates"]] == ["Q8_0", "Q6_K"]
    assert {"quant", "bytes", "tokens_per_sec", "fully_on_gpu", "size_vram"} <= set(rec["candidates"][0])
    assert "model" not in rec["candidates"][0] and rec["min_tokens_per_sec"] == 20.0


def test_run_round0_converts_base_snapshot(home):
    paths, pp, tools = home
    client = FakeClient({"Q8_0": 99.0})
    res = export.run(JobContext(None), paths, pp, 0, {"base_only": True}, client=client)
    snap = export.snapshot_dir(paths, defaults.BASE_MODEL, defaults.BASE_REVISION)
    assert tools[0][2].endswith(str(Path("export_tmp") / "base"))  # hardlinked staging dir, not the HF cache
    assert res["ollama_model"] == "ftm-exp:r000" and res["chosen_quant"] == "Q8_0"
    assert not (snap / "chat_template.jinja").exists() and (snap / "model.safetensors").stat().st_size == 4096


def test_run_none_fast_enough_flags_fastest(home):
    paths, pp, _ = home
    client = FakeClient({"Q8_0": 5.0, "Q6_K": 8.0, "Q5_K_M": 7.0, "Q4_K_M": 6.0})
    res = export.run(JobContext(None), paths, pp, 1, {}, client=client)
    assert res["chosen_quant"] == "Q6_K" and res["met_target"] is False
    assert any("No quant reached 20.0 tok/s" in w for w in res["warnings"])
    assert client.models == {"ftm-exp:r001"}


def test_run_without_quantizer_converts_q8_directly(home, monkeypatch):
    paths, pp, tools = home
    monkeypatch.setattr("ftm.ollama.find_quantizer", lambda: None)
    res = export.run(JobContext(None), paths, pp, 1, {}, client=FakeClient({"Q8_0": 50.0}))
    assert len(tools) == 1 and tools[0][4] == "q8_0"
    assert res["chosen_quant"] == "Q8_0" and any("llama-quantize was not found" in w for w in res["warnings"])
    assert read_json(pp.round_dir(1) / "export.json")["gguf_bf16_bytes"] is None


def test_run_failure_removes_temp_models_and_tmp(home):
    paths, pp, _ = home
    client = FakeClient({"Q8_0": 5.0, "Q6_K": 8.0}, fail_create="q6_k")
    with pytest.raises(FtmError) as e:
        export.run(JobContext(None), paths, pp, 1, {}, client=client)
    assert e.value.code == "OLLAMA_CREATE"
    assert client.models == set()  # the Q8_0 best-so-far temp was removed too
    assert not (pp.round_dir(1) / "export_tmp").exists()
    assert not (pp.round_dir(1) / "export.json").exists()


def test_run_preflight_errors(home, monkeypatch):
    paths, pp, _ = home
    ctx = JobContext(None)
    with pytest.raises(FtmError) as e:
        export.run(ctx, paths, pp, 2, {}, client=FakeClient({}))
    assert e.value.code == "NO_ADAPTER"

    class Down(FakeClient):
        def version(self):
            raise FtmError("OLLAMA_DOWN", "no", retryable=True)
    with pytest.raises(FtmError) as e:
        export.run(ctx, paths, pp, 1, {}, client=Down({}))
    assert e.value.code == "OLLAMA_DOWN" and e.value.retryable

    Usage = namedtuple("Usage", "total used free")
    monkeypatch.setattr(export.shutil, "disk_usage", lambda p: Usage(100, 100, 0))
    with pytest.raises(FtmError) as e:
        export.run(ctx, paths, pp, 1, {}, client=FakeClient({}))
    assert e.value.code == "DISK"


def test_run_missing_base_model(home):
    paths, pp, _ = home
    snap = export.snapshot_dir(paths, defaults.BASE_MODEL, defaults.BASE_REVISION)
    (snap / "model.safetensors").unlink()
    with pytest.raises(FtmError) as e:
        export.run(JobContext(None), paths, pp, 1, {}, client=FakeClient({}))
    assert e.value.code == "NO_BASE_MODEL" and "ftm setup" in e.value.hint


def test_run_removes_stale_temp_models_from_a_killed_export(home):
    paths, pp, _ = home
    client = FakeClient({"Q8_0": 50.0})
    client.models |= {"ftm-exp:r001-tmp-q4_k_m", "ftm-exp:r001-tmp-q6_k"}  # left by `ftm job cancel`
    res = export.run(JobContext(None), paths, pp, 1, {}, client=client)
    assert res["chosen_quant"] == "Q8_0"
    assert client.models == {"ftm-exp:r001"}


# ---- --reexport: rebuild the measured quant only (review state#2 / ml#0) ---------------------------
def test_reexport_quant_resolution():
    prev = {"chosen_quant": "Q8_0"}
    assert export.reexport_quant(prev, None, 1, True) == "Q8_0"
    assert export.reexport_quant(prev, ["q8_0"], 1, True) == "Q8_0"
    assert export.reexport_quant(None, ["Q6_K"], 1, False) == "Q6_K"
    assert export.reexport_quant(None, None, 1, False) is None  # nothing measured: the ladder may run
    for prev_, quants, measured, code in ((prev, ["Q4_K_M"], True, "REEXPORT_QUANT_MISMATCH"),
                                          (None, None, True, "NO_EXPORT_RECORD"),
                                          (None, ["Q8_0", "Q6_K"], False, "BAD_QUANT"),
                                          (None, ["Q3_X"], False, "BAD_QUANT")):
        with pytest.raises(FtmError) as e:
            export.reexport_quant(prev_, quants, 1, measured)
        assert e.value.code == code


def _exported_round(pp, quant="Q8_0", tag="b13085"):
    rd = pp.round_dir(1)
    (rd / "eval").mkdir(parents=True, exist_ok=True)
    (rd / "eval" / "outputs.jsonl").write_text("{}\n", encoding="utf-8")
    old = {"round": 1, "chosen_quant": quant, "tokens_per_sec": 42.0, "fully_on_gpu": True, "met_target": True,
           "candidates": [{"quant": quant, "tokens_per_sec": 42.0, "fully_on_gpu": True}], "min_tokens_per_sec": 20.0,
           "require_gpu": True, "llama_cpp_tag": tag, "created": "2026-01-01T00:00:00Z", "ollama_model": "ftm-exp:r001"}
    (rd / "export.json").write_text(json.dumps(old), encoding="utf-8")
    return old


def test_reexport_rebuilds_the_recorded_quant_even_when_a_lower_one_would_win_now(home):
    paths, pp, tools = home
    old = _exported_round(pp, "Q8_0", tag="b12000")
    # VRAM is busy now: Q8_0 is too slow, the ladder would pick Q6_K
    client = FakeClient({"Q8_0": 5.0, "Q6_K": 30.0, "Q5_K_M": 30.0, "Q4_K_M": 40.0})
    res = export.run(JobContext(None), paths, pp, 1, {"base_only": False, "reexport": True}, client=client)
    assert res["chosen_quant"] == "Q8_0" and res["reexport"] is True
    assert [c[2] for c in client.calls if c[0] == "create"] == ["FROM ./model-Q8_0.gguf"]  # no ladder
    assert [t[3] for t in tools[1:]] == ["Q8_0"]
    assert client.models == {"ftm-exp:r001"}
    rec = read_json(pp.round_dir(1) / "export.json")
    # the benchmark the round was measured with is kept; the fresh bench is recorded separately
    assert rec["chosen_quant"] == "Q8_0" and rec["tokens_per_sec"] == 42.0 and rec["met_target"] is True
    assert rec["candidates"] == old["candidates"] and rec["created"] == old["created"]
    assert rec["reexport_bench"]["tokens_per_sec"] == 5.0 and rec["reexported"]
    assert any("llama.cpp b13085" in w for w in rec["warnings"]) and any("5.0 tok/s" in w for w in rec["warnings"])


def test_reexport_never_switches_quant(home, monkeypatch):
    paths, pp, _ = home
    _exported_round(pp, "Q6_K")
    client = FakeClient({"Q8_0": 50.0, "Q6_K": 50.0})
    with pytest.raises(FtmError) as e:
        export.run(JobContext(None), paths, pp, 1, {"reexport": True, "quants": ["Q8_0"]}, client=client)
    assert e.value.code == "REEXPORT_QUANT_MISMATCH"
    monkeypatch.setattr("ftm.ollama.find_quantizer", lambda: None)  # Q6_K needs llama-quantize
    with pytest.raises(FtmError) as e:
        export.run(JobContext(None), paths, pp, 1, {"reexport": True}, client=client)
    assert e.value.code == "REEXPORT_UNAVAILABLE"
    assert read_json(pp.round_dir(1) / "export.json")["chosen_quant"] == "Q6_K"  # untouched
    assert not any(c[0] == "create" for c in client.calls)


def test_reexport_without_record_after_eval_refuses(home):
    paths, pp, _ = home
    _exported_round(pp)
    (pp.round_dir(1) / "export.json").unlink()
    with pytest.raises(FtmError) as e:
        export.run(JobContext(None), paths, pp, 1, {"reexport": True}, client=FakeClient({"Q8_0": 50.0}))
    assert e.value.code == "NO_EXPORT_RECORD"
