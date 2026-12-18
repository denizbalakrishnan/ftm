import json
import sys
from pathlib import Path

import pytest

from ftm import defaults
from ftm import hardware as hwm
from ftm.paths import Paths


# ---- parsers ---------------------------------------------------------------------------------
def test_parse_nvidia_smi_single():
    gpus = hwm.parse_nvidia_smi("NVIDIA GeForce GTX 1650, 4096, 3203, 610.88, 7.5\n")
    assert gpus == [{"index": 0, "name": "NVIDIA GeForce GTX 1650", "vram_total_mb": 4096, "vram_used_mb": 3203,
                     "driver_version": "610.88", "compute_capability": "7.5"}]


def test_parse_nvidia_smi_multi_and_na_and_comma_name():
    out = ("NVIDIA RTX 4090, 24564, 512, 580.65.06, 8.9\n"
           "Weird, Name GPU, 8192, [N/A], 580.65.06, [N/A]\n"
           "\n")
    gpus = hwm.parse_nvidia_smi(out)
    assert len(gpus) == 2
    assert gpus[1]["name"] == "Weird, Name GPU"
    assert gpus[1]["vram_used_mb"] == 0
    assert gpus[1]["compute_capability"] is None


def test_parse_nvidia_smi_without_cc_and_garbage():
    assert hwm.parse_nvidia_smi("Tesla K80, 11441, 0, 470.82", with_cc=False)[0]["compute_capability"] is None
    assert hwm.parse_nvidia_smi("NVIDIA-SMI has failed because it couldn't communicate with the driver.") == []
    assert hwm.parse_nvidia_smi("No devices were found") == []
    assert hwm.parse_nvidia_smi("GPU, [N/A], 0, 1, 7.5") == []  # no total memory


def test_driver_major_and_best_gpu():
    assert hwm.driver_major("610.88") == 610
    assert hwm.driver_major("580.65.06") == 580
    assert hwm.driver_major(None) is None
    assert hwm.driver_major("n/a") is None
    a = {"vram_total_mb": 4096, "vram_used_mb": 3000}
    b = {"vram_total_mb": 8192, "vram_used_mb": 1000}
    assert hwm.best_gpu([a, b]) is b
    assert hwm.best_gpu([]) is None
    assert hwm.usable_vram_gb({"vram_total_mb": 4096, "vram_used_mb": 1024}) == 3.0
    assert hwm.usable_vram_gb({"vram_total_mb": 100, "vram_used_mb": 200}) == 0.0


def test_parse_meminfo_and_cpuinfo():
    total, avail = hwm.parse_meminfo("MemTotal:       16303676 kB\nMemFree: 1 kB\nMemAvailable:    8151838 kB\n")
    assert total == pytest.approx(15.5, abs=0.1) and avail == pytest.approx(7.8, abs=0.1)
    assert hwm.parse_meminfo("") == (None, None)
    assert hwm.parse_cpuinfo_name("processor\t: 0\nmodel name\t: AMD Ryzen 5 5600X\n") == "AMD Ryzen 5 5600X"
    assert hwm.parse_cpuinfo_name("Hardware\t: BCM2835\n") == "BCM2835"
    assert hwm.parse_cpuinfo_name("nothing") is None


def test_norm_arch():
    assert hwm.norm_arch("AMD64") == "x86_64"
    assert hwm.norm_arch("aarch64") == "arm64"
    assert hwm.norm_arch("") == "unknown"


@pytest.mark.parametrize("value,expected", [
    (None, defaults.OLLAMA_URL),
    ("", defaults.OLLAMA_URL),
    ("   ", defaults.OLLAMA_URL),
    ("0.0.0.0", "http://127.0.0.1:11434"),
    ("0.0.0.0:8080", "http://127.0.0.1:8080"),
    ("localhost", "http://localhost:11434"),
    ("127.0.0.1:11434", "http://127.0.0.1:11434"),
    ("http://localhost", "http://localhost:80"),  # Ollama semantics: explicit scheme -> scheme port
    ("https://ollama.example.com", "https://ollama.example.com:443"),
    ("http://10.0.0.5:9999/", "http://10.0.0.5:9999"),
    ("example.com:1234/ollama", "http://example.com:1234/ollama"),
    ("[::]:11434", "http://127.0.0.1:11434"),
    ("[::1]:11434", "http://[::1]:11434"),
    ("host:notaport", "http://127.0.0.1:11434"),
])
def test_normalize_ollama_host(value, expected):
    assert hwm.normalize_ollama_host(value) == expected


def test_ollama_url_reads_env(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "0.0.0.0:5000")
    assert hwm.ollama_url() == "http://127.0.0.1:5000"
    monkeypatch.setenv("OLLAMA_HOST", "")
    assert hwm.ollama_url() == defaults.OLLAMA_URL


def test_parse_ollama_version():
    assert hwm.parse_ollama_version("ollama version is 0.40.22") == "0.40.22"
    assert hwm.parse_ollama_version("Warning: could not connect\nclient version is 0.5.1-rc2") == "0.5.1-rc2"
    assert hwm.parse_ollama_version("nope") is None


def test_ollama_candidates():
    win = hwm.ollama_candidates("windows", {"LOCALAPPDATA": "C:/Users/x/AppData/Local"})
    assert win == [Path("C:/Users/x/AppData/Local/Programs/Ollama/ollama.exe")]
    mac = hwm.ollama_candidates("macos", {})
    assert Path("/Applications/Ollama.app/Contents/Resources/ollama") in mac
    assert Path("/usr/local/bin/ollama") in hwm.ollama_candidates("linux", {})


def test_find_quantizer_windows_layout(tmp_path):
    exe = tmp_path / "Ollama" / "ollama.exe"
    q = tmp_path / "Ollama" / "lib" / "ollama" / "llama-quantize.exe"
    q.parent.mkdir(parents=True)
    exe.write_text("")
    q.write_text("")
    assert hwm.find_quantizer(exe) == q


def test_find_quantizer_linux_and_mac_layouts(tmp_path):
    exe = tmp_path / "usr" / "local" / "bin" / "ollama"
    q = tmp_path / "usr" / "local" / "lib" / "ollama" / "llama-quantize"
    exe.parent.mkdir(parents=True)
    q.parent.mkdir(parents=True)
    exe.write_text("")
    q.write_text("")
    assert hwm.find_quantizer(exe) == q
    app = tmp_path / "Ollama.app" / "Contents"
    mexe = app / "MacOS" / "ollama"
    mq = app / "Resources" / "llama-quantize"
    mexe.parent.mkdir(parents=True)
    mq.parent.mkdir(parents=True)
    mexe.write_text("")
    mq.write_text("")
    assert hwm.find_quantizer(mexe) == mq
    assert hwm.find_quantizer(None) is None


# ---- disk / install state ------------------------------------------------------------------------
def test_setup_disk_need():
    base = defaults.MERGED_GB + defaults.GGUF_BF16_GB + defaults.DISK_RESERVE_GB
    assert hwm.setup_disk_need_gb(True, True) == round(base, 1)
    assert hwm.setup_disk_need_gb(False, False) == round(base + defaults.TRAIN_VENV_GB + defaults.BASE_DOWNLOAD_GB, 1)


def test_nearest_existing_and_disk_free(tmp_path):
    deep = tmp_path / "a" / "b" / "c"
    assert hwm.nearest_existing(deep) == tmp_path
    assert hwm.disk_free_gb(deep) > 0


def make_snapshot(paths: Paths, shards=("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"),
                  missing: int = 0) -> Path:
    snap = hwm.base_snapshot_dir(paths)
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}")
    (snap / "tokenizer.json").write_text("{}")
    (snap / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {f"w{i}": s for i, s in enumerate(shards)}}))
    for s in shards[: len(shards) - missing]:
        (snap / s).write_bytes(b"x")
    return snap


def test_model_complete(tmp_path):
    paths = Paths(tmp_path)
    assert not hwm.model_complete(hwm.base_snapshot_dir(paths))
    snap = make_snapshot(paths, missing=1)
    assert not hwm.model_complete(snap)
    (snap / "model-00002-of-00002.safetensors").write_bytes(b"x")
    assert hwm.model_complete(snap)
    assert "models--Qwen--Qwen3-1.7B" in str(snap) and defaults.BASE_REVISION in str(snap)


def test_install_state(tmp_path):
    paths = Paths(tmp_path)
    st = hwm.install_state(paths)
    assert st == {"train_venv": False, "base_model": False, "converter_tags": []}
    conv = paths.llama_cpp_dir("b1")
    conv.mkdir(parents=True)
    (conv / "convert_hf_to_gguf.py").write_text("")
    paths.train_python.parent.mkdir(parents=True)
    paths.train_python.write_text("")
    st = hwm.install_state(paths)
    assert st["train_venv"] and st["converter_tags"] == ["b1"]


# ---- assessment ----------------------------------------------------------------------------------
def base_hw(**over):
    gpu = {"name": "NVIDIA GeForce RTX 3060", "vram_total_mb": 12288, "vram_used_mb": 500,
           "driver_version": "590.10", "compute_capability": "8.6"}
    hw = {
        "os": "linux", "accelerator": "cuda", "gpu": gpu, "gpus": [gpu], "compute_capability": "8.6",
        "usable_vram_gb": 11.5, "vram_total_gb": 12.0, "ram_gb": 32.0, "disk_free_gb": 100.0,
        "disk_needed_gb": 10.0, "home_warnings": [], "nvidia_note": None,
        "ollama": {"installed": True, "running": True, "url": "http://127.0.0.1:11434", "version": "0.40.22",
                   "path": "/usr/local/bin/ollama",
                   "quantizer": "/usr/local/lib/ollama/llama-quantize", "resident_vram_gb": 0.0, "resident_models": []},
        "tools": {"uv": "/usr/bin/uv", "git": "/usr/bin/git"},
        "installed": {"train_venv": True, "base_model": True, "converter_tags": ["b13085"]},
    }
    hw.update(over)
    return hw


def codes(issues):
    return [i["code"] for i in issues]


def test_assess_ok():
    warnings, blockers = hwm.assess(base_hw())
    assert warnings == [] and blockers == []


def test_assess_low_vram_is_train_scoped():
    hw = base_hw(usable_vram_gb=0.55)
    hw["gpu"] = dict(hw["gpu"], vram_total_mb=4096, vram_used_mb=3536)
    _, blockers = hwm.assess(hw)
    assert codes(blockers) == ["LOW_VRAM"]
    assert blockers[0]["scope"] == "train"
    assert "Close them" in blockers[0]["hint"]
    assert hwm.setup_blockers({"blockers": blockers}) == []


WIN_COUNTERS = (
    "1728\tdwm\t1575000000\n"           # desktop compositor, NVIDIA adapter
    "20664\tDiscord\t126877696\n"
    "20664\tDiscord\t1048576\n"         # same pid on a second adapter: summed
    "99\tpython\t2400000000\n"          # excluded pid (ftm itself)
    "garbage line\n"
    "12\t\t5242880\n"                   # process exited: no name
    "13\ttiny\t1000\n"                  # under 1 MB: dropped
)


def test_parse_gpu_process_memory():
    users = hwm.parse_gpu_process_memory(WIN_COUNTERS, exclude_pids=(99,))
    assert users == [{"pid": 1728, "name": "dwm", "mb": 1502}, {"pid": 20664, "name": "Discord", "mb": 122},
                     {"pid": 12, "name": "pid 12", "mb": 5}]
    assert hwm.parse_gpu_process_memory("") == []


def test_vram_users_hint_names_the_desktop_compositor():
    users = hwm.parse_gpu_process_memory(WIN_COUNTERS, exclude_pids=(99,))
    hint = hwm.vram_users_hint(users)
    assert "desktop compositor (dwm.exe) ~1502 MB" in hint and "Discord ~122 MB" in hint
    assert "draws your screen" in hint and "sign out" in hint
    plain = hwm.vram_users_hint([{"pid": 5, "name": "game", "mb": 900}])
    assert "game ~900 MB" in plain and "compositor" not in plain
    assert hwm.vram_users_hint([]) == ""


def test_assess_low_vram_hint_uses_measured_users():
    hw = base_hw(usable_vram_gb=0.5, vram_users=[{"pid": 1728, "name": "dwm", "mb": 1300}])
    hw["gpu"] = dict(hw["gpu"], vram_total_mb=4096, vram_used_mb=3584)
    _, blockers = hwm.assess(hw)
    assert codes(blockers) == ["LOW_VRAM"]
    assert "desktop compositor" in blockers[0]["hint"] and "games, browsers" not in blockers[0]["hint"]
    assert blockers[0]["hint"].startswith("3.5 GB of VRAM is in use. Largest VRAM users: the Windows desktop ")
    assert blockers[0]["hint"].endswith("Close them and run `ftm doctor` again.")
    assert "first training run needs 3.0 GB" in blockers[0]["message"] and "ftm train" in blockers[0]["message"]


def test_gpu_memory_users_linux_parses_compute_apps_of_that_gpu(monkeypatch):
    monkeypatch.setattr(hwm.sys, "platform", "linux")
    monkeypatch.setattr(hwm, "_nvidia_smi_path", lambda: "/usr/bin/nvidia-smi")

    def fake(argv, timeout=0):
        if argv[1].startswith("--query-gpu"):
            return 0, "0, GPU-aaa\n1, GPU-bbb\n"
        return 0, ("GPU-aaa, 4242, /usr/bin/ollama, 1800\nGPU-bbb, 99, /opt/game, x, 3000\n"
                   "GPU-aaa, 77, [N/A], [N/A]\n")
    monkeypatch.setattr(hwm, "_run", fake)
    assert hwm.gpu_memory_users({"index": 0}) == [{"pid": 4242, "name": "ollama", "mb": 1800}]
    assert hwm.gpu_memory_users({"index": 1}) == [{"pid": 99, "name": "game, x", "mb": 3000}]
    monkeypatch.setattr(hwm, "_run", lambda argv, timeout=0: (1, "boom"))
    assert hwm.gpu_memory_users({"index": 0}) == []


WIN_RAW = ("A\t0x0_0x114ab\t1363148800\n"      # NVIDIA adapter, 1300 MB used
           "A\t0x0_0x12538\t0\n"               # basic render driver
           "A\t0x0_0x999\t400000000\n"         # an integrated GPU
           "P\t1728\t0x0_0x114ab\tdwm\t1575000000\n"
           "P\t1728\t0x0_0x999\tdwm\t300000000\n"
           "P\t20664\t0x0_0x114ab\tDiscord\t126877696\n"
           "P\tbad\t0x0_0x114ab\tx\t1\n")


def test_windows_counters_keep_only_the_assessed_adapter():
    lines = hwm.parse_windows_gpu_counters(WIN_RAW, gpu_used_mb=1300)
    users = hwm.parse_gpu_process_memory(lines)
    assert users == [{"pid": 1728, "name": "dwm", "mb": 1502}, {"pid": 20664, "name": "Discord", "mb": 121}]
    # without nvidia-smi's figure: the busiest adapter
    assert hwm.parse_windows_gpu_counters(WIN_RAW, None) == lines
    assert hwm.parse_windows_gpu_counters("P\t1\tx\ty\t5\n", 100) == ""


def test_running_ftm_jobs_are_labelled_not_blamed():
    users = [{"pid": 4876, "name": "python", "mb": 2289}, {"pid": 1728, "name": "dwm", "mb": 1300}]
    jobs = [{"id": "train-p-r003-x", "kind": "train", "pid": 4876, "launcher_pid": 30668, "status": "running"}]
    labelled = hwm.label_ftm_jobs(users, jobs)
    assert labelled[0]["name"] == "ftm train job train-p-r003-x" and labelled[0]["ftm_job"] == "train-p-r003-x"
    hint = hwm.vram_users_hint(labelled)
    assert "ftm job wait train-p-r003-x" in hint and "not another program" in hint
    assert "desktop compositor" in hint  # dwm advice even when it is not the largest user
    hw = base_hw(usable_vram_gb=0.4, vram_users=labelled)
    hw["gpu"] = dict(hw["gpu"], vram_total_mb=4096, vram_used_mb=3686)
    low = hwm.assess(hw)[1][0]
    assert low["hint"].endswith("run `ftm doctor` again once the job ends.") and "Close them" not in low["hint"]


def test_assess_small_gpu_hint():
    hw = base_hw(usable_vram_gb=1.9)
    hw["gpu"] = dict(hw["gpu"], vram_total_mb=2048, vram_used_mb=100)
    _, blockers = hwm.assess(hw)
    assert "at least 3 GB" in blockers[0]["hint"]


def test_assess_old_driver_and_old_gpu():
    hw = base_hw(compute_capability="6.1")
    hw["gpu"] = dict(hw["gpu"], driver_version="535.104")
    _, blockers = hwm.assess(hw)
    assert set(codes(blockers)) == {"DRIVER", "GPU_TOO_OLD"}
    assert all(b["scope"] == "setup" for b in blockers)


def test_assess_unknown_cc_warns():
    warnings, blockers = hwm.assess(base_hw(compute_capability=None))
    assert codes(warnings) == ["NO_COMPUTE_CAP"] and blockers == []


def test_assess_no_gpu_linux_and_intel_mac():
    _, b = hwm.assess(base_hw(accelerator="cpu", gpu=None, gpus=[], nvidia_note="nvidia-smi failed: boom"))
    assert codes(b) == ["NO_GPU"] and "nvidia-smi failed" in b[0]["hint"]
    _, b = hwm.assess(base_hw(os="macos", accelerator="cpu", gpu=None, gpus=[]))
    assert codes(b) == ["NO_GPU"] and "Intel Mac" in b[0]["message"]
    # no PyTorch wheels for macOS x86_64: setup itself is blocked, with an accurate hint
    assert b[0]["scope"] == "setup" and "no PyTorch wheels for Intel macOS" in b[0]["message"]
    assert "Apple Silicon Mac, Linux or Windows with an NVIDIA GPU" in b[0]["hint"]
    assert codes(hwm.setup_blockers({"blockers": b})) == ["NO_GPU"]
    # Linux/Windows without a GPU can still install (CPU wheels exist) for --smoke
    _, b = hwm.assess(base_hw(accelerator="cpu", gpu=None, gpus=[]))
    assert b[0]["scope"] == "train"


def test_assess_mps_low_memory_blocks_training():
    w, b = hwm.assess(base_hw(os="macos", accelerator="mps", gpu=None, gpus=[], ram_gb=8.0, usable_vram_gb=4.8))
    assert codes(b) == ["LOW_UNIFIED_MEMORY"] and b[0]["scope"] == "train"
    assert "8.1 GB" in b[0]["message"] and "16 GB" in b[0]["message"]
    assert hwm.setup_blockers({"blockers": b}) == []
    w, b = hwm.assess(base_hw(os="macos", accelerator="mps", gpu=None, gpus=[], ram_gb=16.0, usable_vram_gb=9.6))
    assert b == [] and "LOW_UNIFIED_MEMORY" not in codes(w)


def test_assess_ollama_server_without_local_cli_blocks_export():
    # Docker / remote Ollama: the API answers but `ollama create` (export) needs the local CLI
    hw = base_hw()
    hw["ollama"] = {"installed": True, "running": True, "path": None, "url": "http://10.0.0.5:11434",
                    "quantizer": None, "resident_vram_gb": 0.0, "resident_models": []}
    w, b = hwm.assess(hw)
    assert codes(b) == ["NO_OLLAMA_CLI"] and b[0]["scope"] == "train"
    assert "same machine" in b[0]["message"] and "http://10.0.0.5:11434" in b[0]["message"]
    assert "NO_QUANTIZER" not in codes(w)
    assert hwm.setup_blockers({"blockers": b}) == []


def test_assess_home_hints_follow_the_home_source():
    hw = base_hw(disk_free_gb=5.0, home_warnings=["too long"])
    b = {x["code"]: x for x in hwm.assess(hw)[1]}
    assert b["HOME_PATH"]["hint"].startswith("Run `ftm config set home C:\\ftm`")
    assert "ftm config set home <path on a bigger drive>" in b["DISK"]["hint"]
    b = {x["code"]: x for x in hwm.assess(dict(hw, home_source="env"))[1]}
    for code in ("HOME_PATH", "DISK"):
        assert "plugin's `home` option" in b[code]["hint"] and "overrides" in b[code]["hint"]
        assert "Run `ftm config set home" not in b[code]["hint"]
    assert "C:\\ftm" in b["HOME_PATH"]["hint"]


def test_assess_ollama_states():
    hw = base_hw()
    hw["ollama"] = {"installed": False, "running": False}
    assert codes(hwm.assess(hw)[1]) == ["NO_OLLAMA"]
    hw["ollama"] = {"installed": True, "running": False, "url": "http://127.0.0.1:11434"}
    assert codes(hwm.assess(hw)[1]) == ["OLLAMA_DOWN"]
    hw["ollama"] = {"installed": True, "running": True, "path": "/usr/bin/ollama", "quantizer": None,
                    "resident_vram_gb": 1.2,
                    "resident_models": ["ftm-x:r001"]}
    w, b = hwm.assess(hw)
    assert set(codes(w)) == {"NO_QUANTIZER", "OLLAMA_VRAM"} and b == []


def test_assess_tools_disk_ram_home():
    hw = base_hw(disk_free_gb=5.0, ram_gb=6.0, home_warnings=["too long"])
    hw["tools"] = {"uv": None, "git": None}
    w, b = hwm.assess(hw)
    assert set(codes(b)) == {"HOME_PATH", "NO_GIT", "DISK"}
    assert set(codes(w)) == {"NO_UV", "LOW_RAM"}
    disk = next(x for x in b if x["code"] == "DISK")
    assert "5.0 GB" in disk["hint"]
    assert {x["code"] for x in hwm.setup_blockers({"blockers": b})} == {"HOME_PATH", "NO_GIT", "DISK"}


# ---- doctor summary ------------------------------------------------------------------------------
def test_doctor_summary_ok():
    hw = base_hw()
    hw["warnings"], hw["blockers"] = hwm.assess(hw)
    status, summary, nxt = hwm.doctor_summary(hw)
    assert status == "ok" and summary.startswith("Ready") and nxt == []
    assert "RTX 3060" in summary and "0.40.22" in summary


def test_doctor_summary_blocked():
    hw = base_hw(usable_vram_gb=0.5)
    hw["warnings"], hw["blockers"] = hwm.assess(hw)
    status, summary, nxt = hwm.doctor_summary(hw)
    assert status == "needs_action" and summary.startswith("Blocked")
    assert nxt[-1] == "ftm doctor"


def test_doctor_summary_needs_setup():
    hw = base_hw(installed={"train_venv": False, "base_model": True, "converter_tags": []})
    hw["warnings"], hw["blockers"] = hwm.assess(hw)
    status, summary, nxt = hwm.doctor_summary(hw)
    assert status == "needs_action" and nxt == ["ftm setup"]
    assert "training environment" in summary and "GGUF converter" in summary


def test_doctor_summary_mps_and_cpu():
    hw = base_hw(os="macos", accelerator="mps", gpu=None, gpus=[], usable_vram_gb=19.2, ram_gb=32.0)
    hw["warnings"], hw["blockers"] = hwm.assess(hw)
    assert "Apple Silicon" in hwm.doctor_summary(hw)[1]
    hw = base_hw(accelerator="cpu", gpu=None, gpus=[])
    hw["warnings"], hw["blockers"] = hwm.assess(hw)
    assert "CPU only" in hwm.doctor_summary(hw)[1]


# ---- detect (integration, deterministic) -----------------------------------------------------------
def test_detect_no_torch_and_shape(tmp_path, monkeypatch):
    monkeypatch.setattr(hwm, "query_nvidia", lambda: ([{"name": "GPU", "vram_total_mb": 4096, "vram_used_mb": 400,
                                                         "driver_version": "610.88", "compute_capability": "7.5"}], None))
    monkeypatch.setattr(hwm, "probe_ollama", lambda url, timeout=1: {"running": True, "version": "0.40.22",
                                                                     "resident_vram_gb": 0.0, "resident_models": []})
    monkeypatch.setattr(hwm, "is_apple_silicon", lambda: False)
    hw = hwm.detect(tmp_path / "home")
    assert "torch" not in sys.modules
    assert hw["accelerator"] == ("cuda" if sys.platform != "darwin" else "cpu")
    if sys.platform != "darwin":
        assert hw["usable_vram_gb"] == pytest.approx(3.61, abs=0.01)
        assert hw["driver_ok"] is True
    assert hw["ollama"]["running"] and hw["ollama"]["version"] == "0.40.22"
    assert hw["installed"]["train_venv"] is False
    assert hw["disk_needed_gb"] == hwm.setup_disk_need_gb(False, False)
    assert isinstance(hw["warnings"], list) and isinstance(hw["blockers"], list)
    json.dumps(hw)  # envelope-serialisable


def test_detect_names_vram_users_only_when_short(tmp_path, monkeypatch):
    used = {"mb": 400}
    monkeypatch.setattr(hwm, "os_name", lambda: "windows")
    monkeypatch.setattr(hwm, "query_nvidia", lambda: ([{"name": "GPU", "vram_total_mb": 4096, "vram_used_mb": used["mb"],
                                                         "driver_version": "610.88", "compute_capability": "7.5"}], None))
    monkeypatch.setattr(hwm, "probe_ollama", lambda url, timeout=1: {"running": True, "version": "0.40.22",
                                                                     "resident_vram_gb": 0.0, "resident_models": []})
    monkeypatch.setattr(hwm, "is_apple_silicon", lambda: False)
    monkeypatch.setattr(hwm, "gpu_memory_users", lambda gpu=None: pytest.fail("probed with enough VRAM free"))
    hw = hwm.detect(tmp_path)
    assert "vram_users" not in hw and "LOW_VRAM" not in codes(hw["blockers"])
    used["mb"] = 3800
    monkeypatch.setattr(hwm, "gpu_memory_users", lambda gpu=None: [{"pid": 1728, "name": "dwm", "mb": 1400}])
    hw = hwm.detect(tmp_path)
    assert hw["vram_users"] == [{"pid": 1728, "name": "dwm", "mb": 1400}]
    low = next(b for b in hw["blockers"] if b["code"] == "LOW_VRAM")
    assert "desktop compositor (dwm.exe) ~1400 MB" in low["hint"]
    json.dumps(hw)


def test_detect_mps(tmp_path, monkeypatch):
    monkeypatch.setattr(hwm, "query_nvidia", lambda: ([], None))
    monkeypatch.setattr(hwm, "probe_ollama", lambda url, timeout=1: {"running": False, "resident_vram_gb": 0.0,
                                                                     "resident_models": [], "error": "x"})
    monkeypatch.setattr(hwm, "is_apple_silicon", lambda: True)
    monkeypatch.setattr(hwm, "ram_gb", lambda: (32.0, 20.0))
    hw = hwm.detect(tmp_path)
    assert hw["accelerator"] == "mps" and hw["unified_memory"]
    assert hw["usable_vram_gb"] == pytest.approx(defaults.MPS_MEMORY_FRACTION * 32.0)


def test_run_probe_never_raises():
    rc, out = hwm._run(["definitely-not-a-real-binary-ftm"])
    assert rc == -1 and out
    rc, out = hwm._run([sys.executable, "-c", "print('hi')"])
    assert rc == 0 and "hi" in out


def test_ram_and_cpu_name_live():
    total, _ = hwm.ram_gb()
    assert total is None or total > 0
    assert isinstance(hwm.cpu_name(), str)


def test_probe_ollama_unreachable():
    info = hwm.probe_ollama("http://127.0.0.1:9", timeout=0.5)
    assert info["running"] is False and "error" in info


# ---- multi-GPU: the measured GPU is the one training uses ------------------------------------------
def test_parse_nvidia_smi_reads_the_index_field():
    assert hwm.NVIDIA_QUERY.startswith("index,") and hwm.NVIDIA_QUERY_NO_CC.startswith("index,")
    out = ("0, NVIDIA GeForce RTX 2080 Ti, 11264, 300, 590.10, 7.5\n"
           "1, Weird, Name 3060, 12288, 200, 590.10, 8.6\n")
    gpus = hwm.parse_nvidia_smi(out)
    assert [(g["index"], g["name"]) for g in gpus] == [(0, "NVIDIA GeForce RTX 2080 Ti"), (1, "Weird, Name 3060")]
    assert hwm.parse_nvidia_smi("3, Tesla T4, 15360, 0, 590.10", with_cc=False)[0]["index"] == 3
    # without the field the row position is the index (nvidia-smi lists GPUs in index order)
    assert [g["index"] for g in hwm.parse_nvidia_smi("A, 4096, 0, 590.1, 7.5\nB, 8192, 0, 590.1, 8.6")] == [0, 1]


def test_visible_gpus_and_pin_env():
    gpus = [{"index": 0, "vram_total_mb": 11264, "vram_used_mb": 300},
            {"index": 1, "vram_total_mb": 12288, "vram_used_mb": 200}]
    assert hwm.visible_gpus(gpus, None) == gpus and hwm.visible_gpus(gpus, "") == gpus
    assert hwm.visible_gpus(gpus, "0") == [gpus[0]]
    assert hwm.visible_gpus(gpus, "1, 0") == gpus
    assert hwm.visible_gpus(gpus, "GPU-1234abcd") == gpus  # UUIDs: not interpreted
    assert hwm.visible_gpus(gpus, "7") == []
    assert hwm.cuda_pin_env(1) == {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "1"}


def _two_gpus():
    return ([{"index": 0, "name": "RTX 2080 Ti", "vram_total_mb": 11264, "vram_used_mb": 300,
              "driver_version": "590.10", "compute_capability": "7.5"},
             {"index": 1, "name": "RTX 3060", "vram_total_mb": 12288, "vram_used_mb": 200,
              "driver_version": "590.10", "compute_capability": "8.6"}], None)


def test_chosen_gpu_index_is_the_one_detect_sizes_for(tmp_path, monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(hwm, "os_name", lambda: "linux")
    monkeypatch.setattr(hwm, "query_nvidia", _two_gpus)
    monkeypatch.setattr(hwm, "probe_ollama", lambda url, timeout=1: {"running": True, "version": "0.40.22",
                                                                     "resident_vram_gb": 0.0, "resident_models": []})
    monkeypatch.setattr(hwm, "is_apple_silicon", lambda: False)
    assert hwm.chosen_gpu_index() == 1
    hw = hwm.detect(tmp_path)
    assert hw["gpu_index"] == 1 and hw["gpu"]["name"] == "RTX 3060" and hw["compute_capability"] == "8.6"
    # once the train worker pins a GPU, detect (and so the resolved config) follows that GPU
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    hw = hwm.detect(tmp_path)
    assert hw["gpu_index"] == 0 and hw["compute_capability"] == "7.5"
    assert hwm.chosen_gpu_index() == 0
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5")
    hw = hwm.detect(tmp_path)
    assert hw["accelerator"] == "cpu" and "hides every NVIDIA GPU" in hw["nvidia_note"]


def test_chosen_gpu_index_none_on_macos(monkeypatch):
    monkeypatch.setattr(hwm, "os_name", lambda: "macos")
    monkeypatch.setattr(hwm, "query_nvidia", lambda: pytest.fail("no nvidia-smi on macOS"))
    assert hwm.chosen_gpu_index() is None


def test_home_source(tmp_path, monkeypatch):
    from ftm import paths as pm
    monkeypatch.setattr(pm, "CONFIG_FILE", tmp_path / "cfg" / "config.json")
    env_home, cfg_home = tmp_path / "env-home", tmp_path / "cfg-home"
    monkeypatch.setenv("FTM_HOME", str(env_home))
    pm.save_config({"home": str(cfg_home)})
    assert pm.home_source(env_home) == "env"
    assert pm.home_source(cfg_home) == "config"
    assert pm.home_source(tmp_path / "other") == "cli"
    monkeypatch.setenv("FTM_HOME", "${user_config.home}")  # unset plugin option
    assert pm.home_source(env_home) == "cli"
    assert pm.home_source(Path.home() / "ftm") == "default"
