import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from ftm import defaults, hardware
from ftm import setup_env as se
from ftm.paths import Paths
from ftm.util import FtmError, read_json


class FakeCtx:
    def __init__(self):
        self.logs: list[str] = []
        self.progress_calls: list[tuple] = []

    def log(self, msg):
        self.logs.append(msg)

    def progress(self, step, total=None, message=""):
        self.progress_calls.append((step, total, message))


def hw_for(accel="cuda", os_kind="windows", uv="uv", git="git", cc="7.5"):
    return {"accelerator": accel, "os": os_kind, "compute_capability": cc, "tools": {"uv": uv, "git": git},
            "blockers": [], "warnings": []}


# ---- command construction ---------------------------------------------------------------------
def test_torch_requirement():
    assert se.torch_requirement("cuda", "windows") == (f"torch=={defaults.TORCH_VERSION}+cu132", defaults.TORCH_CUDA_INDEX)
    assert se.torch_requirement("cuda", "linux")[1] == defaults.TORCH_CUDA_INDEX
    assert se.torch_requirement("mps", "macos") == (f"torch=={defaults.TORCH_VERSION}", None)
    assert se.torch_requirement("cpu", "macos")[1] is None
    assert se.torch_requirement("cpu", "linux") == (f"torch=={defaults.TORCH_VERSION}+cpu", defaults.TORCH_CPU_INDEX)


def test_train_requirements_bnb_only_for_cuda():
    assert defaults.BITSANDBYTES in se.train_requirements("cuda")
    assert defaults.BITSANDBYTES not in se.train_requirements("mps")
    assert defaults.BITSANDBYTES not in se.train_requirements("cpu")
    assert set(defaults.TRAIN_PACKAGES) <= set(se.train_requirements("cpu"))


def test_venv_command():
    v = Path("/h/train-venv")
    assert se.venv_command("uv", v) == ["uv", "venv", "--python", defaults.SETUP_PYTHON, str(v)]
    assert se.venv_command(None, v, "/py") == ["/py", "-m", "venv", str(v)]


def test_pip_install_command_uv_and_pip():
    py = Path("/h/train-venv/bin/python")
    c = se.pip_install_command("uv", py, ["torch==2.15.0+cu132"], defaults.TORCH_CUDA_INDEX)
    assert c[:6] == ["uv", "pip", "install", "--python", str(py), "--no-cache"]
    assert c[-3:] == ["--index-url", defaults.TORCH_CUDA_INDEX, "torch==2.15.0+cu132"]
    assert "--torch-backend" not in " ".join(c)
    c = se.pip_install_command(None, py, ["peft==0.22.0"], None, Path("/c.txt"))
    assert c[:4] == [str(py), "-m", "pip", "install"] and "--no-cache-dir" in c
    assert c[-3:] == ["-c", str(Path("/c.txt")), "peft==0.22.0"]


def test_install_env_disables_caches(monkeypatch):
    monkeypatch.setenv("VIRTUAL_ENV", "/light")
    env = se.install_env()
    assert env["UV_NO_CACHE"] == "1" and env["PIP_NO_CACHE_DIR"] == "1" and "VIRTUAL_ENV" not in env


def test_model_command_and_env(tmp_path):
    paths = Paths(tmp_path)
    cmd = se.model_command(paths.train_python)
    assert cmd[0] == str(paths.train_python) and cmd[-2:] == [defaults.BASE_MODEL, defaults.BASE_REVISION]
    env = se.model_env(paths, {})
    assert env["HF_HOME"] == str(paths.hf_home)


def test_converter_commands():
    clone, sparse = se.converter_commands("git", "b13085", Path("/t/llama.cpp-b13085"))
    assert clone == ["git", "clone", "--depth", "1", "--branch", "b13085", "--filter=blob:none", "--sparse",
                     defaults.LLAMA_CPP_REPO, str(Path("/t/llama.cpp-b13085"))]
    assert sparse[:6] == ["git", "-C", str(Path("/t/llama.cpp-b13085")), "sparse-checkout", "set", "--no-cone"]
    assert sparse[6:] == defaults.LLAMA_CPP_SPARSE_PATHS


# ---- installed packages ---------------------------------------------------------------------------
def fake_venv(paths: Paths, dists: dict[str, str], posix: bool = False) -> None:
    paths.train_python.parent.mkdir(parents=True, exist_ok=True)
    paths.train_python.write_text("")
    sp = paths.train_venv / ("lib/python3.11/site-packages" if posix else "Lib/site-packages")
    for name, ver in dists.items():
        (sp / f"{name.replace('-', '_')}-{ver}.dist-info").mkdir(parents=True, exist_ok=True)


FULL_CUDA = {"torch": "2.15.0+cu132", "transformers": "5.27.1", "peft": "0.22.0", "trl": "1.20.0",
             "accelerate": "1.16.0", "datasets": "5.2.0", "sentencepiece": "0.2.3", "protobuf": "4.25.9",
             "numpy": "2.4.6", "PyYAML": "6.0.5", "httpx": "0.29.0", "psutil": "7.2.2", "bitsandbytes": "0.51.0"}


@pytest.mark.parametrize("posix", [False, True])
def test_installed_dists(tmp_path, posix):
    paths = Paths(tmp_path)
    fake_venv(paths, {"torch": "2.15.0+cu132", "huggingface-hub": "2.7.0"}, posix=posix)
    d = se.installed_dists(paths.train_venv)
    assert d["torch"] == "2.15.0+cu132" and d["huggingface-hub"] == "2.7.0"


@pytest.mark.parametrize("req,ok", [
    ("torch==2.15.0+cu132", True), ("torch==2.15.0", True), ("torch==2.15.0+cpu", False), ("torch==2.14.0", False),
    ("numpy>=2.2,<3", True), ("numpy>=2.5,<3", False), ("protobuf>=4.21,<5", True), ("PyYAML>=6,<7", True),
    ("psutil>=5.9", True), ("missing==1.0", False), ("httpx>=0.27,<1", True), ("sentencepiece>=0.2,<0.3", True),
])
def test_requirement_met(req, ok):
    d = {se._norm(k): v for k, v in FULL_CUDA.items()}
    assert se.requirement_met(req, d) is ok


# ---- verification ----------------------------------------------------------------------------------
GOOD = {"torch": "2.15.0+cu132", "cuda_available": True, "cuda_op_ok": True, "capability": [7, 5],
        "arch_list": ["sm_75", "sm_80", "sm_86"], "bitsandbytes": "0.51.0", "transformers": "5.27.1",
        "peft": "0.22.0", "trl": "1.20.0", "accelerate": "1.16.0", "datasets": "5.2.0", "mps_available": False}


def test_check_verify_good_and_failures():
    assert se.check_verify(GOOD, "cuda", "7.5") == []
    assert any("cannot see the GPU" in p for p in se.check_verify({**GOOD, "cuda_available": False}, "cuda", "7.5"))
    assert any("sm_75" in p for p in se.check_verify({**GOOD, "arch_list": ["sm_80"]}, "cuda", "7.5"))
    assert se.check_verify({**GOOD, "arch_list": ["sm_70", "compute_70"]}, "cuda", "7.5") == []  # PTX JIT
    bnb = dict(GOOD)
    del bnb["bitsandbytes"]
    bnb["bitsandbytes_error"] = "ImportError('x')"
    assert any("bitsandbytes" in p for p in se.check_verify(bnb, "cuda", "7.5"))
    assert any("expected 2.15.0" in p for p in se.check_verify({**GOOD, "torch": "2.9.0"}, "cuda", "7.5"))
    assert any("peft" in p for p in se.check_verify({**GOOD, "peft": "0.1.0"}, "cuda", "7.5"))
    assert any("fp16" in p for p in se.check_verify({**GOOD, "cuda_op_ok": False}, "cuda", "7.5"))
    mps = {**GOOD, "torch": "2.15.0", "cuda_available": False, "mps_available": True}
    assert se.check_verify(mps, "mps", None) == []
    assert any("MPS" in p for p in se.check_verify({**mps, "mps_available": False}, "mps", None))


def test_parse_prefixed_and_fingerprint():
    out = "noise\nFTM_VERIFY {\"torch\": \"x\"}\nmore"
    assert json.loads(se.parse_prefixed(out, se.VERIFY_PREFIX)) == {"torch": "x"}
    assert se.parse_prefixed("nothing", se.VERIFY_PREFIX) is None
    assert "torch=2.15.0" in se.env_fingerprint({"torch": "2.15.0"})


@pytest.mark.parametrize("text,needle", [
    ("OSError: [Errno 28] No space left on device", "disk"),
    ("httpx.ConnectError: getaddrinfo failed", "Network"),
    ("PermissionError: [WinError 32] being used by another process", "locked"),
    ("No solution found when resolving dependencies", "resolved"),
    ("fatal: Remote branch b999999 not found in upstream origin", "tag"),
    ("something else", "job log"),
])
def test_diagnose(text, needle):
    assert needle in se.diagnose(text)


def make_snapshot(paths: Paths) -> Path:
    snap = hardware.base_snapshot_dir(paths)
    snap.mkdir(parents=True, exist_ok=True)
    for f in ("config.json", "tokenizer.json", "model.safetensors"):
        (snap / f).write_text("{}")
    return snap


# ---- planning ----------------------------------------------------------------------------------------
def complete_home(paths: Paths, tag: str = "b13085") -> None:
    fake_venv(paths, FULL_CUDA)
    dists = se.installed_dists(paths.train_venv)
    (paths.train_venv / se.MARKER).write_text(json.dumps({"fingerprint": se.env_fingerprint(dists),
                                                          "accelerator": "cuda"}))
    make_snapshot(paths)
    conv = paths.llama_cpp_dir(tag)
    (conv / "gguf-py" / "gguf").mkdir(parents=True)
    (conv / "convert_hf_to_gguf.py").write_text("")


def test_plan_fresh_home(tmp_path):
    plan = se.plan_setup(hw_for(), Paths(tmp_path / "home"))
    assert [s["name"] for s in plan["steps"]] == list(se.STEPS)
    assert plan["todo"] == list(se.STEPS)
    assert plan["installer"] == "uv" and plan["llama_cpp_tag"] == defaults.LLAMA_CPP_FALLBACK_TAG
    assert plan["torch"].endswith("+cu132") and plan["download_gb"] > defaults.BASE_DOWNLOAD_GB
    torch_cmd = plan["steps"][1]["commands"][0]
    assert "--index-url" in torch_cmd and defaults.TORCH_CUDA_INDEX in torch_cmd


def test_plan_complete_home_skips_everything(tmp_path):
    paths = Paths(tmp_path)
    complete_home(paths)
    plan = se.plan_setup(hw_for(), paths)
    assert plan["todo"] == [] and plan["download_gb"] == 0


def test_plan_detects_wrong_torch_variant_and_stale_marker(tmp_path):
    paths = Paths(tmp_path)
    complete_home(paths)
    fake_venv(paths, {"torch": "2.15.0+cpu"})  # second dist-info dir for torch: emulate replacement
    for d in (paths.train_venv / "Lib" / "site-packages").glob("torch-2.15.0+cu132.dist-info"):
        d.rmdir()
    plan = se.plan_setup(hw_for(), paths)
    assert plan["todo"] == ["torch", "verify"]


def test_plan_mps_has_no_bnb_and_pypi_torch(tmp_path):
    plan = se.plan_setup(hw_for("mps", "macos", uv=None), Paths(tmp_path))
    assert plan["installer"] == "pip" and plan["torch_index"] == "https://pypi.org/simple"
    assert "bitsandbytes" not in plan["steps"][2]["commands"][0]


# ---- converter ---------------------------------------------------------------------------------------
def test_ensure_converter_already_present_needs_no_git(tmp_path, monkeypatch):
    paths = Paths(tmp_path)
    complete_home(paths)
    monkeypatch.setattr(se.shutil, "which", lambda name: None)
    assert se.ensure_converter(paths, "b13085") == paths.llama_cpp_dir("b13085")


def test_ensure_converter_errors(tmp_path, monkeypatch):
    paths = Paths(tmp_path)
    with pytest.raises(FtmError) as e:
        se.ensure_converter(paths, "b1; rm -rf /")
    assert e.value.code == "BAD_TAG"
    monkeypatch.setattr(se.shutil, "which", lambda name: None)
    with pytest.raises(FtmError) as e:
        se.ensure_converter(paths, "b13085")
    assert e.value.code == "NO_GIT"


def fake_git(fail_at: int | None = None, populate: bool = True):
    calls = []

    def run(cmd, **kw):
        calls.append(cmd)
        if fail_at is not None and len(calls) == fail_at:
            return subprocess.CompletedProcess(cmd, 128, "", "fatal: Remote branch bX not found in upstream origin")
        if cmd[1] == "clone":
            dest = Path(cmd[-1])
            dest.mkdir(parents=True)
            (dest / ".git").mkdir()
            ro = dest / ".git" / "pack.idx"
            ro.write_text("x")
            ro.chmod(0o444)  # git packs are read-only; cleanup must cope
        elif cmd[3] == "sparse-checkout" and populate:
            dest = Path(cmd[2])
            (dest / "gguf-py" / "gguf").mkdir(parents=True)
            (dest / "convert_hf_to_gguf.py").write_text("")
        return subprocess.CompletedProcess(cmd, 0, "ok", "")

    return run, calls


def test_ensure_converter_clones_atomically(tmp_path, monkeypatch):
    paths = Paths(tmp_path)
    run, calls = fake_git()
    monkeypatch.setattr(se.subprocess, "run", run)
    logs = []
    dest = se.ensure_converter(paths, "b13085", log=logs.append, git="git")
    assert se.converter_ready(dest) and not dest.with_name(dest.name + ".partial").exists()
    assert len(calls) == 2 and any(m.startswith("$ git clone") for m in logs)
    # idempotent: no more git calls
    se.ensure_converter(paths, "b13085", git="git")
    assert len(calls) == 2


def test_ensure_converter_failure_cleans_partial(tmp_path, monkeypatch):
    paths = Paths(tmp_path)
    run, _ = fake_git(fail_at=2)
    monkeypatch.setattr(se.subprocess, "run", run)
    with pytest.raises(FtmError) as e:
        se.ensure_converter(paths, "bX", git="git")
    assert e.value.code == "CONVERTER_FETCH" and e.value.retryable and "tag" in e.value.hint
    assert not paths.llama_cpp_dir("bX").with_name("llama.cpp-bX.partial").exists()


def test_ensure_converter_incomplete_layout(tmp_path, monkeypatch):
    paths = Paths(tmp_path)
    run, _ = fake_git(populate=False)
    monkeypatch.setattr(se.subprocess, "run", run)
    with pytest.raises(FtmError) as e:
        se.ensure_converter(paths, "b13085", git="git")
    assert e.value.code == "CONVERTER_INCOMPLETE"
    assert not paths.llama_cpp_dir("b13085").exists()



def test_ensure_converter_locked_move_is_retryable(tmp_path, monkeypatch):
    paths = Paths(tmp_path)
    run, _ = fake_git()
    monkeypatch.setattr(se.subprocess, "run", run)

    def locked(src, dst):
        raise PermissionError(32, "The process cannot access the file because it is being used by another process")

    monkeypatch.setattr(se.os, "replace", locked)
    with pytest.raises(FtmError) as e:
        se.ensure_converter(paths, "b13085", git="git")
    assert e.value.code == "CONVERTER_FETCH" and e.value.retryable and "holding files" in e.value.hint

# ---- streaming runner ----------------------------------------------------------------------------------
def test_run_streaming_success_and_progress(monkeypatch):
    monkeypatch.setattr(defaults, "SETUP_PROGRESS_SECONDS", 0)
    ctx = FakeCtx()
    rc, out = se.run_streaming([sys.executable, "-c", "import time; print('a'); time.sleep(1.2); print('b')"],
                               ctx, 2, 6, "Doing", probe=lambda: "probe!")
    assert rc == 0 and out.splitlines() == ["a", "b"]
    assert "a" in ctx.logs and ctx.logs[0].startswith("$ ")
    assert any("probe!" in m for _, _, m in ctx.progress_calls)


def test_run_streaming_failure_and_missing_program():
    ctx = FakeCtx()
    rc, out = se.run_streaming([sys.executable, "-c", "import sys; print('boom'); sys.exit(3)"], ctx, 1, 1, "x")
    assert rc == 3 and "boom" in out
    with pytest.raises(FtmError) as e:
        se.run_streaming(["no-such-program-ftm-xyz"], ctx, 1, 1, "x")
    assert e.value.code == "SETUP_START"
    with pytest.raises(FtmError) as e:
        se._must(1, "line\nNo space left on device", "SETUP_TORCH", "Install PyTorch")
    assert e.value.code == "SETUP_TORCH" and "disk" in e.value.hint and e.value.retryable


# ---- the job -------------------------------------------------------------------------------------------
@pytest.fixture
def fake_machine(monkeypatch):
    """detect() -> a CUDA machine; run_streaming -> simulate each command's effect on disk."""
    state = {"hw": dict(hw_for(), installed={}, compute_capability="7.5"), "cmds": []}
    monkeypatch.setattr(se, "detect", lambda home: dict(state["hw"]))
    monkeypatch.setattr(se, "disk_free_gb", lambda p: 100.0)

    def fake_stream(argv, ctx, step, total, label, env=None, cwd=None, probe=None):
        state["cmds"].append(argv)
        text = " ".join(argv)
        paths = state["paths"]
        if argv[1:2] == ["venv"]:
            fake_venv(paths, {})
        elif "torch==" in text:
            fake_venv(paths, {"torch": "2.15.0+cu132"})
        elif "transformers==5.27.1" in text:
            assert "-c" in argv and Path(argv[argv.index("-c") + 1]).read_text().strip() == "torch==2.15.0+cu132"
            fake_venv(paths, {k: v for k, v in FULL_CUDA.items() if k != "torch"})
        elif se.VERIFY_CODE in argv:
            return 0, "FTM_VERIFY " + json.dumps(GOOD)
        elif se.MODEL_CODE in argv:
            snap = make_snapshot(paths)
            return 0, "FTM_MODEL " + str(snap)
        elif "--help" in argv:
            return 0, "usage: convert_hf_to_gguf.py"
        return 0, ""

    def fake_conv(paths, tag, log=None, git=None):
        conv = paths.llama_cpp_dir(tag)
        (conv / "gguf-py" / "gguf").mkdir(parents=True, exist_ok=True)
        (conv / "convert_hf_to_gguf.py").write_text("")
        return conv

    monkeypatch.setattr(se, "run_streaming", fake_stream)
    monkeypatch.setattr(se, "ensure_converter", fake_conv)
    return state


def test_run_fresh_then_idempotent(tmp_path, fake_machine):
    paths = Paths(tmp_path / "home")
    fake_machine["paths"] = paths
    ctx = FakeCtx()
    res = se.run(ctx, paths, {"accelerator": "cuda"})
    assert res["ran"] == list(se.STEPS)
    kinds = [c[1] if len(c) > 1 else c[0] for c in fake_machine["cmds"]]
    assert kinds[0] == "venv"
    assert res["torch"] == "2.15.0+cu132" and res["versions"]["bitsandbytes"] == "0.51.0"
    marker = read_json(paths.train_venv / se.MARKER)
    assert marker["fingerprint"] == se.env_fingerprint(se.installed_dists(paths.train_venv))
    assert ctx.progress_calls[-1][:2] == (6, 6)
    n = len(fake_machine["cmds"])
    res2 = se.run(FakeCtx(), paths, {})
    assert res2["ran"] == [] and len(fake_machine["cmds"]) == n
    assert all(s["status"] == "skipped" for s in res2["steps"])


def test_run_refuses_on_setup_blockers_but_not_vram(tmp_path, fake_machine):
    paths = Paths(tmp_path)
    fake_machine["paths"] = paths
    complete_home(paths)
    fake_machine["hw"]["blockers"] = [{"code": "LOW_VRAM", "message": "m", "hint": "h", "scope": "train"}]
    assert se.run(FakeCtx(), paths, {})["ran"] == []
    fake_machine["hw"]["blockers"].append({"code": "DISK", "message": "no disk", "hint": "free", "scope": "setup"})
    with pytest.raises(FtmError) as e:
        se.run(FakeCtx(), paths, {})
    assert e.value.code == "DISK"


def test_run_verify_failure_reports_problems(tmp_path, fake_machine, monkeypatch):
    paths = Paths(tmp_path)
    fake_machine["paths"] = paths
    fake_venv(paths, FULL_CUDA)
    monkeypatch.setattr(se, "run_streaming", lambda argv, *a, **k: (0, "FTM_VERIFY " + json.dumps(
        {**GOOD, "cuda_available": False})))
    with pytest.raises(FtmError) as e:
        se.run(FakeCtx(), paths, {})
    assert e.value.code == "SETUP_VERIFY" and "cannot see the GPU" in e.value.message


def test_run_disk_check(tmp_path, fake_machine, monkeypatch):
    paths = Paths(tmp_path)
    fake_machine["paths"] = paths
    fake_venv(paths, {})
    monkeypatch.setattr(se, "disk_free_gb", lambda p: 1.0)
    with pytest.raises(FtmError) as e:
        se.run(FakeCtx(), paths, {})
    assert e.value.code == "DISK"


def test_light_env_never_imports_torch():
    assert "torch" not in sys.modules


@pytest.mark.slow
def test_real_converter_fetch(tmp_path):
    """Network: real sparse clone of the fallback tag (~5 MB)."""
    if not hardware.find_tool("git"):
        pytest.skip("git missing")
    t0 = time.time()
    dest = se.ensure_converter(Paths(tmp_path), defaults.LLAMA_CPP_FALLBACK_TAG)
    assert se.converter_ready(dest) and (dest / "conversion").is_dir()
    assert time.time() - t0 < 300
