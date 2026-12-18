"""Hardware and readiness detection for `ftm doctor` (light env: never imports torch).

`detect(home)` gathers facts with subprocess probes and stdlib calls; every parser is a pure
function so it can be unit-tested with captured outputs. Problems are reported as issue dicts
`{"code", "message", "hint", "scope"}` where scope is `setup` (blocks `ftm setup` and everything
after it) or `train` (blocks training / export / eval, not setup).
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from . import defaults
from .paths import Paths, home_source, home_warnings

NVIDIA_QUERY = "index,name,memory.total,memory.used,driver_version,compute_cap"
NVIDIA_QUERY_NO_CC = "index,name,memory.total,memory.used,driver_version"
_NA = {"", "[n/a]", "n/a", "[not supported]", "not supported", "[unknown error]"}


# ---- small helpers --------------------------------------------------------------
def _run(argv: list[str], timeout: float = defaults.CMD_TIMEOUT_S) -> tuple[int, str]:
    """Run a probe command; never raises. Returns (returncode, stdout+stderr); rc -1 = not runnable."""
    kwargs: dict[str, Any] = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        cp = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, check=False,
                            encoding="utf-8", errors="replace", **kwargs)
    except (OSError, subprocess.SubprocessError) as e:
        return -1, str(e)
    return cp.returncode, (cp.stdout or "") + (cp.stderr or "")


def _issue(code: str, message: str, hint: str, scope: str = "setup") -> dict[str, str]:
    return {"code": code, "message": message, "hint": hint, "scope": scope}


def os_name() -> str:
    if sys.platform == "win32":
        return "windows"
    if sys.platform == "darwin":
        return "macos"
    return "linux"


def norm_arch(machine: str) -> str:
    m = machine.lower()
    if m in ("amd64", "x86_64", "x64"):
        return "x86_64"
    if m in ("arm64", "aarch64", "armv8"):
        return "arm64"
    return m or "unknown"


# ---- NVIDIA ------------------------------------------------------------------------
def _num(s: str) -> float | None:
    s = s.strip()
    if s.lower() in _NA:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def parse_nvidia_smi(output: str, with_cc: bool = True) -> list[dict[str, Any]]:
    """Parse `nvidia-smi --query-gpu=<NVIDIA_QUERY> --format=csv,noheader,nounits` output.

    The leading `index` (nvidia-smi = PCI bus order) is optional; without it a row's position is its index.
    """
    gpus = []
    n_fields = 5 if with_cc else 4
    position = -1
    for line in output.splitlines():
        line = line.strip()
        if not line or line.lower().startswith(("index", "name", "failed", "nvidia-smi has failed", "no devices")):
            continue
        position += 1
        index = position
        head, sep, rest = line.partition(",")
        if sep and head.strip().isdigit():  # a GPU name is never all digits
            index, line = int(head.strip()), rest.strip()
        parts = line.rsplit(",", n_fields - 1)  # GPU names could contain commas; numbers cannot
        if len(parts) != n_fields:
            continue
        total, used = _num(parts[1]), _num(parts[2])
        if total is None:
            continue
        cc = parts[4].strip() if with_cc else ""
        gpus.append({
            "index": index,
            "name": parts[0].strip(),
            "vram_total_mb": int(total),
            "vram_used_mb": int(used) if used is not None else 0,
            "driver_version": parts[3].strip() if parts[3].strip().lower() not in _NA else None,
            "compute_capability": cc if cc and cc.lower() not in _NA and _num(cc) is not None else None,
        })
    return gpus


def driver_major(version: str | None) -> int | None:
    m = re.match(r"\s*(\d+)", version or "")
    return int(m.group(1)) if m else None


def best_gpu(gpus: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The GPU with the most free VRAM (ties: most total)."""
    if not gpus:
        return None
    return max(gpus, key=lambda g: (g["vram_total_mb"] - g["vram_used_mb"], g["vram_total_mb"]))


def visible_gpus(gpus: list[dict[str, Any]], cuda_visible: str | None) -> list[dict[str, Any]]:
    """Restrict to CUDA_VISIBLE_DEVICES when it lists nvidia-smi indices (the train worker pins one, with
    CUDA_DEVICE_ORDER=PCI_BUS_ID). Unset, empty or non-numeric values (GPU UUIDs) leave the list unchanged."""
    raw = (cuda_visible or "").strip()
    if not raw:
        return gpus
    try:
        wanted = [int(x) for x in raw.split(",") if x.strip()]
    except ValueError:
        return gpus
    if any(g.get("index") is None for g in gpus):
        return gpus
    return [g for g in gpus if g["index"] in wanted]


def cuda_pin_env(gpu_index: int) -> dict[str, str]:
    """Env vars that make cuda:0 in torch the nvidia-smi GPU `gpu_index` (set before torch touches CUDA)."""
    return {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(int(gpu_index))}


def chosen_gpu_index() -> int | None:
    """nvidia-smi index of the GPU `detect` sizes training for (most free VRAM), or None without NVIDIA GPUs.
    Cheap (one nvidia-smi call): the train worker pins it before importing torch."""
    if os_name() == "macos":
        return None
    gpus, _ = query_nvidia()
    gpu = best_gpu(visible_gpus(gpus, os.environ.get("CUDA_VISIBLE_DEVICES")))
    return gpu.get("index") if gpu else None


def usable_vram_gb(gpu: dict[str, Any]) -> float:
    return round(max(0, gpu["vram_total_mb"] - gpu["vram_used_mb"]) / 1024, 2)


def _nvidia_smi_path() -> str | None:
    found = shutil.which("nvidia-smi")
    if found:
        return found
    if sys.platform == "win32":
        for base in (os.environ.get("ProgramFiles", r"C:\Program Files"), os.environ.get("SystemRoot", r"C:\Windows")):
            for rel in (r"NVIDIA Corporation\NVSMI\nvidia-smi.exe", r"System32\nvidia-smi.exe"):
                p = Path(base) / rel
                if p.exists():
                    return str(p)
    return None


# Windows: dedicated GPU memory per adapter and per process from the "GPU Adapter/Process Memory" performance
# counters (nvidia-smi shows [N/A] per process under WDDM). Lines: "A\t<luid>\t<bytes>" per adapter and
# "P\t<pid>\t<luid>\t<name>\t<bytes>" per process and adapter. Counter names are localized on non-English Windows;
# there the query returns nothing and the hint falls back to the generic text.
_WIN_GPU_USERS_PS = (
    "$ErrorActionPreference='SilentlyContinue';"
    "foreach($s in (Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage').CounterSamples){"
    " if($s.InstanceName -match 'luid_(0x[0-9a-f]+_0x[0-9a-f]+)'){ \"A`t$($Matches[1])`t$([int64]$s.CookedValue)\" } }"
    "foreach($s in (Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage').CounterSamples){"
    " if($s.CookedValue -gt 0 -and $s.InstanceName -match 'pid_(\\d+)_luid_(0x[0-9a-f]+_0x[0-9a-f]+)'){"
    " $p=[int]$Matches[1]; $l=$Matches[2]; $n=(Get-Process -Id $p).ProcessName;"
    " \"P`t$p`t$l`t$n`t$([int64]$s.CookedValue)\" } }"
)
# Windows processes that draw the screen on the display GPU (named in hints instead of their exe names)
_DESKTOP_PROCS = {"dwm": "the Windows desktop compositor (dwm.exe)", "csrss": "Windows (csrss.exe)",
                  "explorer": "Windows Explorer"}


def parse_gpu_process_memory(output: str, exclude_pids: tuple[int, ...] = ()) -> list[dict[str, Any]]:
    """Parse "<pid>\\t<name>\\t<bytes>" lines into [{"pid", "name", "mb"}], one per pid (lines of one pid are
    summed), largest first. Lines that do not parse are skipped; processes under 1 MB are dropped."""
    per: dict[int, dict[str, Any]] = {}
    for line in output.splitlines():
        parts = line.strip().split("\t")
        if len(parts) != 3 or not parts[0].isdigit() or not parts[2].isdigit():
            continue
        pid = int(parts[0])
        if pid in exclude_pids:
            continue
        e = per.setdefault(pid, {"pid": pid, "name": parts[1].strip() or f"pid {pid}", "mb": 0.0})
        e["mb"] += int(parts[2]) / 2**20
    out = [dict(e, mb=int(round(e["mb"]))) for e in per.values() if e["mb"] >= 1]
    return sorted(out, key=lambda e: -e["mb"])


def parse_windows_gpu_counters(output: str, gpu_used_mb: float | None) -> str:
    """Keep the process lines of one adapter, as "<pid>\\t<name>\\t<bytes>" for `parse_gpu_process_memory`.

    The adapter is the one whose dedicated usage is closest to nvidia-smi's used memory for the assessed GPU (the
    counters name adapters by LUID only); without that figure, the busiest adapter. Lines of other adapters (an
    integrated GPU, a second card) are dropped, so nothing is counted twice or for the wrong GPU."""
    adapters: dict[str, int] = {}
    procs: list[tuple[str, str, str, str]] = []
    for line in output.splitlines():
        parts = line.strip().split("\t")
        if len(parts) == 3 and parts[0] == "A" and parts[2].isdigit():
            adapters[parts[1]] = int(parts[2])
        elif len(parts) == 5 and parts[0] == "P" and parts[1].isdigit() and parts[4].isdigit():
            procs.append((parts[1], parts[2], parts[3], parts[4]))
    if not adapters:
        return ""
    if gpu_used_mb is not None:
        luid = min(adapters, key=lambda k: abs(adapters[k] / 2**20 - gpu_used_mb))
    else:
        luid = max(adapters, key=lambda k: adapters[k])
    return "\n".join(f"{pid}\t{name}\t{b}" for pid, lu, name, b in procs if lu == luid)


def gpu_memory_users(gpu: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Processes holding dedicated memory on `gpu` (a `query_nvidia` entry), largest first; [] where it cannot be
    measured.

    Windows reads the performance counters (1-2 s: call it only when VRAM is short). Elsewhere nvidia-smi lists
    the compute processes of that GPU (graphics-only processes are not listed there)."""
    gpu = gpu or {}
    if sys.platform == "win32":
        rc, out = _run(["powershell", "-NoProfile", "-NonInteractive", "-Command", _WIN_GPU_USERS_PS], timeout=20)
        if rc != 0:
            return []
        return parse_gpu_process_memory(parse_windows_gpu_counters(out, gpu.get("vram_used_mb")), (os.getpid(),))
    exe = _nvidia_smi_path()
    if not exe:
        return []
    uuid = None
    if gpu.get("index") is not None:
        rc, out = _run([exe, "--query-gpu=index,uuid", "--format=csv,noheader"])
        for line in out.splitlines() if rc == 0 else []:
            head, _, tail = line.partition(",")
            if head.strip() == str(gpu["index"]):
                uuid = tail.strip()
    rc, out = _run([exe, "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                    "--format=csv,noheader,nounits"])
    if rc != 0:
        return []
    lines = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4 or (uuid and parts[0] != uuid):
            continue
        mb = _num(parts[-1])
        if mb is not None and parts[1].isdigit():
            name = Path(", ".join(parts[2:-1]).replace("\\", "/")).name
            lines.append(f"{parts[1]}\t{name}\t{int(mb * 2**20)}")
    return parse_gpu_process_memory("\n".join(lines), (os.getpid(),))


def label_ftm_jobs(users: list[dict[str, Any]], jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Name the processes of running ftm jobs (`jobs.list_jobs` views) "ftm <kind> job" and mark them."""
    by_pid = {}
    for j in jobs:
        for key in ("pid", "launcher_pid"):
            if j.get(key):
                by_pid[int(j[key])] = j
    out = []
    for u in users:
        j = by_pid.get(u["pid"])
        out.append(dict(u, name=f"ftm {j.get('kind')} job {j.get('id')}", ftm_job=j.get("id")) if j else u)
    return out


def vram_users_hint(users: list[dict[str, Any]], top: int = 4) -> str:
    """Sentences naming the biggest VRAM holders, with advice for running ftm jobs and the desktop compositor."""
    if not users:
        return ""
    shown = users[:top]
    named = [f"{_DESKTOP_PROCS.get(u['name'].lower(), u['name'])} ~{u['mb']} MB" for u in shown]
    text = f"Largest VRAM users: {', '.join(named)}."
    jobs = [u["ftm_job"] for u in shown if u.get("ftm_job")]
    if jobs:
        text += (f" An ftm job is still running and holds VRAM: let it finish (`ftm job wait {jobs[0]}`); it is "
                 "not another program to close.")
    if any(u["name"].lower() == "dwm" for u in shown):
        text += (" This GPU also draws your screen, and the desktop compositor's share grows with screen "
                 "resolution and with apps that draw a lot (wallpaper engines, overlays, browsers, chat apps): "
                 "quit those fully (from the tray too), then sign out and back in to shrink it. Plugging the "
                 "monitor into the motherboard's video output, if the CPU has graphics, frees it entirely.")
    return text


def query_nvidia() -> tuple[list[dict[str, Any]], str | None]:
    """Return (gpus, note). note explains a failure to query an installed nvidia-smi."""
    exe = _nvidia_smi_path()
    if not exe:
        return [], None
    rc, out = _run([exe, f"--query-gpu={NVIDIA_QUERY}", "--format=csv,noheader,nounits"])
    if rc == 0:
        return parse_nvidia_smi(out, with_cc=True), None
    # old drivers do not know the compute_cap field
    rc2, out2 = _run([exe, f"--query-gpu={NVIDIA_QUERY_NO_CC}", "--format=csv,noheader,nounits"])
    if rc2 == 0:
        return parse_nvidia_smi(out2, with_cc=False), "nvidia-smi does not report compute_cap (old driver)"
    return [], f"nvidia-smi failed: {out.strip()[:200]}"


# ---- CPU / RAM ----------------------------------------------------------------------
def parse_meminfo(text: str) -> tuple[float | None, float | None]:
    """(total_gb, available_gb) from /proc/meminfo."""
    vals: dict[str, int] = {}
    for line in text.splitlines():
        m = re.match(r"(\w+):\s+(\d+)\s*kB", line)
        if m:
            vals[m.group(1)] = int(m.group(2))
    total = vals.get("MemTotal")
    avail = vals.get("MemAvailable")
    return (round(total / 1024**2, 1) if total else None, round(avail / 1024**2, 1) if avail else None)


def parse_cpuinfo_name(text: str) -> str | None:
    for line in text.splitlines():
        if line.lower().startswith(("model name", "hardware", "processor")) and ":" in line:
            val = line.split(":", 1)[1].strip()
            if val and not val.isdigit():
                return val
    return None


def _ram_windows() -> tuple[float | None, float | None]:
    import ctypes

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    st = MEMORYSTATUSEX()
    st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):  # type: ignore[attr-defined]
        return None, None
    return round(st.ullTotalPhys / 1024**3, 1), round(st.ullAvailPhys / 1024**3, 1)


def ram_gb() -> tuple[float | None, float | None]:
    try:
        if sys.platform == "win32":
            return _ram_windows()
        if sys.platform == "darwin":
            rc, out = _run(["sysctl", "-n", "hw.memsize"])
            return (round(int(out.strip()) / 1024**3, 1) if rc == 0 and out.strip().isdigit() else None), None
        return parse_meminfo(Path("/proc/meminfo").read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError, AttributeError):
        return None, None


def cpu_name() -> str:
    try:
        if sys.platform == "win32":
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        if sys.platform == "darwin":
            rc, out = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
            if rc == 0 and out.strip():
                return out.strip()
        else:
            name = parse_cpuinfo_name(Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace"))
            if name:
                return name
    except OSError:
        pass
    return platform.processor() or "unknown"


def is_apple_silicon() -> bool:
    if sys.platform != "darwin":
        return False
    if norm_arch(platform.machine()) == "arm64":
        return True
    rc, out = _run(["sysctl", "-n", "hw.optional.arm64"])  # x86 Python under Rosetta on an M-series Mac
    return rc == 0 and out.strip() == "1"


# ---- disk --------------------------------------------------------------------------
def nearest_existing(path: Path) -> Path:
    p = Path(path)
    while not p.exists() and p.parent != p:
        p = p.parent
    return p


def disk_free_gb(path: Path) -> float:
    try:
        return round(shutil.disk_usage(nearest_existing(path)).free / 1024**3, 1)
    except OSError:
        return 0.0


def setup_disk_need_gb(have_venv: bool, have_model: bool) -> float:
    """Free space needed for setup plus the first export, minus what is already installed."""
    need = defaults.MERGED_GB + defaults.GGUF_BF16_GB + defaults.DISK_RESERVE_GB
    if not have_venv:
        need += defaults.TRAIN_VENV_GB
    if not have_model:
        need += defaults.BASE_DOWNLOAD_GB
    return round(need, 1)


# ---- installed state ----------------------------------------------------------------
def base_snapshot_dir(paths: Paths) -> Path:
    repo = "models--" + defaults.BASE_MODEL.replace("/", "--")
    return paths.hf_home / "hub" / repo / "snapshots" / defaults.BASE_REVISION


def model_complete(snapshot: Path) -> bool:
    """config + tokenizer + every safetensors shard named in the index are present."""
    import json

    if not (snapshot / "config.json").exists() or not (snapshot / "tokenizer.json").exists():
        return False
    index = snapshot / "model.safetensors.index.json"
    if index.exists():
        try:
            shards = set(json.loads(index.read_text(encoding="utf-8")).get("weight_map", {}).values())
        except (OSError, ValueError):
            return False
        return bool(shards) and all((snapshot / s).exists() for s in shards)
    return (snapshot / "model.safetensors").exists()


def install_state(paths: Paths) -> dict[str, Any]:
    converters = sorted(p.parent.name.removeprefix("llama.cpp-")
                        for p in paths.tools.glob("llama.cpp-*/convert_hf_to_gguf.py")) if paths.tools.exists() else []
    return {
        "train_venv": paths.train_python.exists(),
        "base_model": model_complete(base_snapshot_dir(paths)),
        "converter_tags": converters,
    }


# ---- Ollama --------------------------------------------------------------------------
def normalize_ollama_host(value: str | None) -> str:
    """OLLAMA_HOST -> client base URL, mirroring Ollama's own parsing (envconfig.Host).

    No scheme -> http + port 11434; explicit http:// -> port 80, https:// -> 443 when no port is
    given; bind-all addresses (0.0.0.0, ::) map to loopback; empty means unset.
    """
    s = (value or "").strip()
    if not s:
        return defaults.OLLAMA_URL
    default_port = 11434
    if "://" in s:
        scheme, rest = s.split("://", 1)
        scheme = scheme.lower()
        default_port = {"http": 80, "https": 443}.get(scheme, 11434)
    else:
        scheme, rest = "http", s
    hostport, _, path = rest.partition("/")
    parts = urlsplit(f"//{hostport}")
    try:
        port = parts.port
    except ValueError:
        port = None
        parts = urlsplit("//127.0.0.1")
    host = parts.hostname or "127.0.0.1"
    if host in ("0.0.0.0", "::", "[::]"):
        host = "127.0.0.1"
    if ":" in host:  # IPv6 literal
        host = f"[{host}]"
    url = f"{scheme}://{host}:{port or default_port}"
    return url + (f"/{path.rstrip('/')}" if path.strip("/") else "")


def ollama_url() -> str:
    from .paths import clean_setting  # an unexpanded `${user_config.ollama_url}` means unset
    return normalize_ollama_host(clean_setting(os.environ.get("OLLAMA_HOST")))


def ollama_candidates(os_kind: str, env: dict[str, str] | None = None) -> list[Path]:
    env = env if env is not None else dict(os.environ)
    out: list[Path] = []
    if os_kind == "windows":
        if env.get("LOCALAPPDATA"):
            out.append(Path(env["LOCALAPPDATA"]) / "Programs" / "Ollama" / "ollama.exe")
        if env.get("ProgramFiles"):
            out.append(Path(env["ProgramFiles"]) / "Ollama" / "ollama.exe")
        return out
    if os_kind == "macos":
        out += [Path("/Applications/Ollama.app/Contents/Resources/ollama"),
                Path.home() / "Applications/Ollama.app/Contents/Resources/ollama",
                Path("/opt/homebrew/bin/ollama")]
    out += [Path("/usr/local/bin/ollama"), Path("/usr/bin/ollama")]
    return out


def find_ollama() -> Path | None:
    found = shutil.which("ollama")
    if found:
        return Path(found)
    for p in ollama_candidates(os_name()):
        if p.exists():
            return p
    return None


def quantizer_candidates(ollama_exe: Path) -> list[Path]:
    """Where an Ollama install keeps its bundled llama-quantize binary."""
    name = "llama-quantize.exe" if ollama_exe.suffix.lower() == ".exe" else "llama-quantize"
    dirs: list[Path] = []
    for exe in dict.fromkeys([ollama_exe, _resolve(ollama_exe)]):
        d = exe.parent
        dirs += [d, d / "lib" / "ollama", d.parent / "lib" / "ollama", d.parent / "Resources",
                 d.parent / "Resources" / "lib" / "ollama"]
    dirs += [Path("/usr/local/lib/ollama"), Path("/usr/lib/ollama")]
    return [d / name for d in dict.fromkeys(dirs)]


def _resolve(p: Path) -> Path:
    try:
        return p.resolve()
    except OSError:
        return p


def find_quantizer(ollama_exe: Path | None) -> Path | None:
    if ollama_exe is None:
        return None
    for c in quantizer_candidates(ollama_exe):
        if c.is_file():
            return c
    return None


def parse_ollama_version(text: str) -> str | None:
    m = re.search(r"(\d+\.\d+\.\d+(?:[-+.\w]*)?)", text or "")
    return m.group(1) if m else None


def probe_ollama(url: str, timeout: float = defaults.PROBE_TIMEOUT_S) -> dict[str, Any]:
    """GET /api/version and /api/ps. Never raises."""
    info: dict[str, Any] = {"running": False, "version": None, "resident_vram_gb": 0.0, "resident_models": []}
    try:
        import httpx

        with httpx.Client(timeout=timeout, trust_env=False) as c:
            r = c.get(f"{url}/api/version")
            r.raise_for_status()
            info["running"] = True
            info["version"] = r.json().get("version")
            try:
                ps = c.get(f"{url}/api/ps").json().get("models") or []
                info["resident_models"] = [m.get("name") for m in ps]
                info["resident_vram_gb"] = round(sum(int(m.get("size_vram") or 0) for m in ps) / 1024**3, 2)
            except Exception:  # noqa: BLE001, S110 - /api/ps is optional detail
                pass
    except Exception as e:  # noqa: BLE001 - any failure means "not reachable"
        info["error"] = f"{type(e).__name__}: {e}"[:200]
    return info


def detect_ollama() -> dict[str, Any]:
    url = ollama_url()
    exe = find_ollama()
    info = probe_ollama(url)
    version = info.get("version")
    if exe is not None and not version:
        rc, out = _run([str(exe), "--version"])
        version = parse_ollama_version(out) if rc == 0 or "version" in out else None
    quant = find_quantizer(exe)
    return {"installed": exe is not None or info["running"], "path": str(exe) if exe else None,
            "url": url, "running": info["running"], "version": version,
            "quantizer": str(quant) if quant else None,
            "resident_models": info["resident_models"], "resident_vram_gb": info["resident_vram_gb"],
            **({"error": info["error"]} if "error" in info and not info["running"] else {})}


# ---- tools -----------------------------------------------------------------------------
def find_tool(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    exe = name + (".exe" if sys.platform == "win32" else "")
    for d in (Path.home() / ".local" / "bin", Path.home() / ".cargo" / "bin"):
        if (d / exe).is_file():
            return str(d / exe)
    return None


# ---- assessment (pure) ----------------------------------------------------------------
def assess(hw: dict[str, Any]) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Derive (warnings, blockers) from the gathered facts. Pure; unit-tested."""
    warnings: list[dict[str, str]] = []
    blockers: list[dict[str, str]] = []
    accel = hw["accelerator"]
    gpu = hw.get("gpu")

    # FTM_HOME (the plugin's `home` option) outranks `ftm config set home`, so that command would not help
    env_home = hw.get("home_source") == "env"
    move_home = ("change the plugin's `home` option (/plugin; it is passed as FTM_HOME and overrides "
                 "`ftm config set home`) to {}" if env_home else "run `ftm config set home {}`")
    for w in hw.get("home_warnings", []):
        hint = move_home.format("C:\\ftm")
        blockers.append(_issue("HOME_PATH", w, hint[0].upper() + hint[1:] + " (any path of at most "
                               f"{defaults.WINDOWS_MAX_HOME_CHARS} characters), then `ftm doctor` again."))

    if accel == "cuda" and gpu:
        cc = hw.get("compute_capability")
        drv = driver_major(gpu.get("driver_version"))
        if drv is not None and drv < defaults.MIN_NVIDIA_DRIVER:
            blockers.append(_issue(
                "DRIVER", f"NVIDIA driver {gpu.get('driver_version')} is older than {defaults.MIN_NVIDIA_DRIVER}, "
                f"which the CUDA 13.2 torch wheels need.",
                f"Update the NVIDIA driver to {defaults.MIN_NVIDIA_DRIVER}+ (nvidia.com/drivers), reboot, "
                "then `ftm doctor`."))
        if cc is not None and float(cc) < defaults.MIN_CUDA_COMPUTE_CAP:
            blockers.append(_issue(
                "GPU_TOO_OLD", f"{gpu['name']} has compute capability {cc}; torch {defaults.TORCH_VERSION}+"
                f"{defaults.TORCH_CUDA_TAG} supports {defaults.MIN_CUDA_COMPUTE_CAP}+ only.",
                "Use a Turing (GTX 16xx / RTX 20xx) or newer NVIDIA GPU, or an Apple Silicon Mac."))
        if cc is None:
            warnings.append(_issue("NO_COMPUTE_CAP", "Could not read the GPU compute capability; assuming "
                                   "fp16 training.", "Update the NVIDIA driver for exact detection.", "train"))
        usable = hw.get("usable_vram_gb") or 0.0
        if usable < defaults.MIN_CUDA_USABLE_VRAM_GB:
            busy = gpu["vram_used_mb"] / 1024
            enough_total = gpu["vram_total_mb"] / 1024 >= defaults.MIN_CUDA_USABLE_VRAM_GB
            users = hw.get("vram_users") or []
            hint = (f"{busy:.1f} GB of VRAM is in use"
                    + (". " + vram_users_hint(users) if users else " by other programs"
                       " (games, browsers, video apps"
                       + (", Ollama" if hw.get("ollama", {}).get("resident_vram_gb") else "") + ").")
                    + (" Close the other programs you can and run `ftm doctor` again once the job ends."
                       if any(u.get("ftm_job") for u in users) else " Close them and run `ftm doctor` again.")
                    if enough_total else
                    f"Training needs a GPU with at least {defaults.MIN_CUDA_USABLE_VRAM_GB:.0f} GB of free VRAM.")
            blockers.append(_issue("LOW_VRAM", f"Only {usable:.2f} GB of VRAM is free on {gpu['name']}: a first "
                                   f"training run needs {defaults.MIN_CUDA_USABLE_VRAM_GB:.1f} GB. Later rounds of a "
                                   "project may still train with less when earlier runs on this GPU measured less "
                                   "(`ftm train` checks and says so).", hint, "train"))
    elif accel == "mps":
        if (hw.get("ram_gb") or 0) < defaults.MPS_MIN_RAM_GB:
            blockers.append(_issue(
                "LOW_UNIFIED_MEMORY", f"{hw.get('ram_gb')} GB unified memory; Apple Silicon trains LoRA on fp32 "
                f"weights (~{defaults.BASE_PARAMS_B * 4:.1f} GB for the {defaults.BASE_PARAMS_B}B-parameter base "
                f"model, plus activations), which needs at least {defaults.MPS_MIN_RAM_GB:.0f} GB.",
                f"Use a Mac with {defaults.MPS_MIN_RAM_GB:.0f} GB+ unified memory, or a machine with an NVIDIA GPU "
                "(3 GB+ VRAM).", "train"))
    else:
        scope = "train"
        if hw["os"] == "macos":  # PyTorch publishes no macOS x86_64 wheels (since 2.2): even setup cannot work
            msg, hint, scope = ("Intel Macs are not supported: there are no PyTorch wheels for Intel macOS.",
                                "Use an Apple Silicon Mac, Linux or Windows with an NVIDIA GPU.", "setup")
        else:
            msg, hint = ("No supported GPU found (needs an NVIDIA GPU with CUDA, or Apple Silicon).",
                         ("If an NVIDIA GPU is installed, install its driver so `nvidia-smi` works; "
                          "otherwise only `ftm train --smoke` (CPU) is possible."))
        if hw.get("nvidia_note"):
            hint = f"{hw['nvidia_note']}. " + hint
        blockers.append(_issue("NO_GPU", msg, hint, scope))

    ol = hw.get("ollama", {})
    if not ol.get("installed"):
        blockers.append(_issue("NO_OLLAMA", "Ollama is not installed.",
                               "Install it from https://ollama.com/download, start it, then `ftm doctor`.", "train"))
    elif not ol.get("running"):
        blockers.append(_issue("OLLAMA_DOWN", f"Ollama is installed but not answering at {ol.get('url')}.",
                               "Start the Ollama app (or `ollama serve`); if OLLAMA_HOST is set, check it.",
                               "train"))
    elif not ol.get("path"):  # a Docker / remote server answers, but `ollama create` needs the local CLI
        blockers.append(_issue(
            "NO_OLLAMA_CLI", f"Ollama answers at {ol.get('url')}, but the `ollama` command is not installed on "
            "this machine. `ftm export` creates models with the local ollama CLI from GGUF files on this disk, so "
            "it needs the CLI on the same machine as the server (a Docker or remote server cannot be used).",
            "Install Ollama on this machine (https://ollama.com/download) and run its server here, then "
            "`ftm doctor`. Serving models that already exist (ask / MCP) still works.", "train"))
    elif not ol.get("quantizer"):
        warnings.append(_issue("NO_QUANTIZER", "Ollama's bundled llama-quantize was not found; exports fall "
                               f"back to {defaults.QUANT_FALLBACK} only.",
                               "Reinstall/update Ollama to get smaller K-quants.", "train"))
    if ol.get("resident_vram_gb"):
        warnings.append(_issue("OLLAMA_VRAM", f"Ollama currently holds {ol['resident_vram_gb']} GB of VRAM "
                               f"({', '.join(ol.get('resident_models') or [])}); it is counted as used.",
                               "It is released after Ollama's keep-alive (5 min) or `ollama stop <model>`.",
                               "train"))

    if not hw["tools"].get("git"):
        blockers.append(_issue("NO_GIT", "git is not installed (needed to fetch the llama.cpp GGUF converter).",
                               "Install git (https://git-scm.com/downloads), then `ftm doctor`."))
    if not hw["tools"].get("uv"):
        warnings.append(_issue("NO_UV", "uv not found; setup falls back to python -m venv + pip (slower).",
                               "Optional: install uv (https://docs.astral.sh/uv/)."))

    free, need = hw.get("disk_free_gb", 0.0), hw.get("disk_needed_gb", 0.0)
    if free < need:
        blockers.append(_issue("DISK", f"{free} GB free at the ftm home; setup plus the first export need "
                               f"{need} GB (incl. a {defaults.DISK_RESERVE_GB:.0f} GB reserve).",
                               f"Free at least {round(need - free, 1)} GB on that drive, or move the home: "
                               + move_home.format("<path on a bigger drive>") + "."))
    ram = hw.get("ram_gb")
    if ram is not None and ram < defaults.RAM_WARN_GB:
        warnings.append(_issue("LOW_RAM", f"{ram} GB RAM; merging the model for export needs about "
                               f"{defaults.RAM_WARN_GB:.0f} GB.", "Close other programs during export.", "train"))
    return warnings, blockers


# ---- entry points -------------------------------------------------------------------------
def detect(home: Path) -> dict[str, Any]:
    """Gather hardware, tools and readiness facts for `home`. Never imports torch; never raises."""
    home = Path(home)
    paths = Paths(home)
    kind = os_name()
    total_ram, avail_ram = ram_gb()
    gpus, nvidia_note = query_nvidia() if kind != "macos" else ([], None)
    apple = is_apple_silicon()
    shown = visible_gpus(gpus, os.environ.get("CUDA_VISIBLE_DEVICES"))
    if gpus and not shown:
        nvidia_note = f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} hides every NVIDIA GPU"
    gpu = best_gpu(shown)
    if gpu:
        accel = "cuda"
        usable = usable_vram_gb(gpu)
        vram_total = round(gpu["vram_total_mb"] / 1024, 2)
    elif apple:
        accel = "mps"
        usable = round(defaults.MPS_MEMORY_FRACTION * (total_ram or 0.0), 2)
        vram_total = total_ram
    else:
        accel, usable, vram_total = "cpu", 0.0, 0.0
    state = install_state(paths)
    hw: dict[str, Any] = {
        "home": str(home),
        "os": kind,
        "platform": platform.platform(),
        "arch": norm_arch(platform.machine()),
        "cpu": {"name": cpu_name(), "cores": os.cpu_count() or 1},
        "ram_gb": total_ram,
        "ram_available_gb": avail_ram,
        "gpus": gpus,
        "gpu": gpu,
        "gpu_index": gpu.get("index") if gpu else None,  # nvidia-smi (PCI bus) index; train pins cuda:0 to it
        "nvidia_note": nvidia_note,
        "apple_silicon": apple,
        "unified_memory": accel == "mps",
        "accelerator": accel,
        "compute_capability": gpu.get("compute_capability") if gpu else None,
        "driver_version": gpu.get("driver_version") if gpu else None,
        "driver_ok": (driver_major(gpu.get("driver_version")) or 0) >= defaults.MIN_NVIDIA_DRIVER if gpu else None,
        "vram_total_gb": vram_total,
        "usable_vram_gb": usable,
        "disk_path": str(nearest_existing(home)),
        "disk_free_gb": disk_free_gb(home),
        "disk_needed_gb": setup_disk_need_gb(state["train_venv"], state["base_model"]),
        "ollama": detect_ollama(),
        "tools": {"uv": find_tool("uv"), "git": find_tool("git"), "nvidia_smi": _nvidia_smi_path()},
        "python": {"version": platform.python_version(), "executable": sys.executable},
        "installed": state,
        "home_warnings": home_warnings(home),
        "home_source": home_source(home),
    }
    if accel == "cuda" and usable < defaults.MIN_CUDA_USABLE_VRAM_GB:  # name the holders only when it matters
        users = gpu_memory_users(gpu)
        try:  # running ftm jobs are named as such, not as programs to close
            from .jobs import ACTIVE, list_jobs
            users = label_ftm_jobs(users, [j for j in list_jobs(paths) if j.get("status") in ACTIVE])
        except Exception:  # noqa: BLE001 - detect() never raises
            pass
        hw["vram_users"] = users
    hw["warnings"], hw["blockers"] = assess(hw)
    return hw


def setup_blockers(hw: dict[str, Any]) -> list[dict[str, str]]:
    """Blockers that stop `ftm setup` (VRAM/Ollama problems do not)."""
    return [b for b in hw.get("blockers", []) if b.get("scope") == "setup"]


def doctor_summary(hw: dict[str, Any]) -> tuple[str, str, list[str]]:
    """(status, one-line summary, next_actions) for the `ftm doctor` envelope."""
    blockers = hw.get("blockers", [])
    if hw["accelerator"] == "cuda" and hw.get("gpu"):
        dev = (f"{hw['gpu']['name']} (cuda, {hw['usable_vram_gb']:.1f}/{hw['vram_total_gb']:.1f} GB free, "
               f"cc {hw.get('compute_capability') or '?'})")
    elif hw["accelerator"] == "mps":
        dev = f"Apple Silicon (mps, {hw['usable_vram_gb']:.1f} GB usable of {hw.get('ram_gb')} GB unified)"
    else:
        dev = "CPU only"
    ol = hw.get("ollama", {})
    ol_s = f"Ollama {ol.get('version')}" + ("" if ol.get("running") else " (not running)") if ol.get("installed") \
        else "no Ollama"
    facts = f"{dev}; {ol_s}; {hw.get('disk_free_gb')} GB free"
    if blockers:
        nxt = [b["hint"] for b in blockers] + ["ftm doctor"]
        first = blockers[0]["message"]
        more = f" (+{len(blockers) - 1} more)" if len(blockers) > 1 else ""
        return "needs_action", f"Blocked: {first}{more} [{facts}]", nxt
    inst = hw.get("installed", {})
    if not inst.get("train_venv") or not inst.get("base_model") or not inst.get("converter_tags"):
        missing = [n for n, ok in (("training environment", inst.get("train_venv")),
                                    ("base model", inst.get("base_model")),
                                    ("GGUF converter", inst.get("converter_tags"))) if not ok]
        return "needs_action", f"Hardware OK: {facts}. Not installed yet: {', '.join(missing)}.", ["ftm setup"]
    warn = f" {len(hw.get('warnings', []))} warning(s)." if hw.get("warnings") else ""
    return "ok", f"Ready: {facts}.{warn}", []
