"""`ftm setup`: build the train venv, download the base model, fetch the GGUF converter.

Runs as the `setup` job in the light env (the train venv does not exist yet). Every step checks
whether its result already exists and skips itself, so re-running setup is cheap and safe.
Command construction and planning are pure functions; `run()` only sequences them.
"""

from __future__ import annotations

import json
import os
import queue
import re
import shutil
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from . import defaults
from .hardware import base_snapshot_dir, detect, disk_free_gb, model_complete, setup_blockers
from .paths import Paths, move_home_hint
from .util import FtmError, dir_size, now_iso, read_json, write_json

STEPS = ("venv", "torch", "packages", "verify", "model", "converter")
STEP_TITLES = {
    "venv": "Create the training virtualenv",
    "torch": "Install PyTorch",
    "packages": "Install the training stack",
    "verify": "Verify the training environment",
    "model": "Download the base model",
    "converter": "Fetch the llama.cpp GGUF converter",
}
MARKER = "ftm-setup.json"  # in the train venv: verified versions fingerprint
CONSTRAINTS = "ftm-constraints.txt"
VERIFY_PREFIX = "FTM_VERIFY "
MODEL_PREFIX = "FTM_MODEL "
VERIFY_CODE = r"""
import json, sys
out = {"python": sys.version.split()[0]}
import torch
out["torch"] = torch.__version__
out["cuda_available"] = bool(torch.cuda.is_available())
out["cuda_version"] = torch.version.cuda
out["arch_list"] = torch.cuda.get_arch_list() if out["cuda_available"] else []
if out["cuda_available"]:
    out["device_name"] = torch.cuda.get_device_name(0)
    out["capability"] = list(torch.cuda.get_device_capability(0))
    x = torch.ones(8, device="cuda", dtype=torch.float16)
    out["cuda_op_ok"] = float((x * 2).sum().item()) == 16.0
mps = getattr(torch.backends, "mps", None)
out["mps_available"] = bool(mps is not None and mps.is_available())
import transformers, peft, trl, accelerate, datasets
for m in (transformers, peft, trl, accelerate, datasets):
    out[m.__name__] = m.__version__
try:
    import bitsandbytes
    out["bitsandbytes"] = bitsandbytes.__version__
except Exception as e:
    out["bitsandbytes_error"] = repr(e)[:300]
print("FTM_VERIFY " + json.dumps(out), flush=True)
"""
MODEL_CODE = r"""
import sys
from huggingface_hub import snapshot_download
p = snapshot_download(repo_id=sys.argv[1], revision=sys.argv[2])
print("FTM_MODEL " + p, flush=True)
"""


class Context(Protocol):  # what jobs.JobContext provides
    def progress(self, step: float, total: float | None = None, message: str = "") -> None: ...
    def log(self, msg: str) -> None: ...


# ---- installed-package inspection (pure-ish, filesystem only) ---------------------------------
def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def site_packages(venv: Path) -> list[Path]:
    win = venv / "Lib" / "site-packages"
    return [win] if win.exists() else sorted(venv.glob("lib/python3*/site-packages"))


def installed_dists(venv: Path) -> dict[str, str]:
    """{normalised name: version} from *.dist-info directory names in the venv."""
    out: dict[str, str] = {}
    for sp in site_packages(venv):
        for d in sp.glob("*.dist-info"):
            name, _, version = d.name[: -len(".dist-info")].rpartition("-")
            if name:
                out[_norm(name)] = version
    return out


def _vtuple(v: str) -> tuple[int, ...]:
    nums = []
    for part in v.split("+")[0].split("."):
        m = re.match(r"\d+", part)
        if not m:
            break
        nums.append(int(m.group()))
    return tuple(nums)


def requirement_met(req: str, dists: dict[str, str]) -> bool:
    """Minimal PEP 440 check for the pins we use: ==, >=, <, <=, > joined by commas."""
    m = re.match(r"^\s*([A-Za-z0-9_.\-]+)\s*(.*)$", req)
    if not m:
        return False
    have = dists.get(_norm(m.group(1)))
    if have is None:
        return False
    for spec in filter(None, (s.strip() for s in m.group(2).split(","))):
        op, want = re.match(r"(==|>=|<=|<|>|~=)?\s*(.+)", spec).groups()  # type: ignore[union-attr]
        op = op or "=="
        if op == "==":
            ok = have == want if "+" in want else have.split("+")[0] == want
        else:
            h, w = _vtuple(have), _vtuple(want)
            ok = {">=": h >= w, "<=": h <= w, "<": h < w, ">": h > w, "~=": h >= w}[op]
        if not ok:
            return False
    return True


# ---- command construction (pure) -------------------------------------------------------------
def torch_requirement(accelerator: str, os_kind: str) -> tuple[str, str | None]:
    """(requirement, index_url or None for PyPI)."""
    v = defaults.TORCH_VERSION
    if accelerator == "cuda":
        return f"torch=={v}+{defaults.TORCH_CUDA_TAG}", defaults.TORCH_CUDA_INDEX
    if os_kind == "macos":
        return f"torch=={v}", None
    return f"torch=={v}+cpu", defaults.TORCH_CPU_INDEX


def train_requirements(accelerator: str) -> list[str]:
    reqs = list(defaults.TRAIN_PACKAGES)
    if accelerator == "cuda":
        reqs.append(defaults.BITSANDBYTES)
    return reqs


def venv_command(uv: str | None, venv: Path, python_exe: str = sys.executable) -> list[str]:
    if uv:
        return [uv, "venv", "--python", defaults.SETUP_PYTHON, str(venv)]
    return [python_exe, "-m", "venv", str(venv)]


def pip_install_command(uv: str | None, train_python: Path, reqs: list[str], index_url: str | None = None,
                        constraints: Path | None = None) -> list[str]:
    if uv:
        cmd = [uv, "pip", "install", "--python", str(train_python), "--no-cache"]
    else:
        cmd = [str(train_python), "-m", "pip", "install", "--no-cache-dir", "--disable-pip-version-check"]
    if index_url:
        cmd += ["--index-url", index_url]
    if constraints:
        cmd += ["-c", str(constraints)]
    return cmd + list(reqs)


def install_env(base: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ if base is None else base)
    env.update(UV_NO_CACHE="1", PIP_NO_CACHE_DIR="1", UV_LINK_MODE="copy", PYTHONIOENCODING="utf-8",
               PIP_DISABLE_PIP_VERSION_CHECK="1", PYTHONUTF8="1")
    env.pop("VIRTUAL_ENV", None)  # never install into the light env by accident
    return env


def model_env(paths: Paths, base: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ if base is None else base)
    env.update(HF_HOME=str(paths.hf_home), HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_PROGRESS_BARS="1",
               PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    return env


def model_command(train_python: Path) -> list[str]:
    return [str(train_python), "-c", MODEL_CODE, defaults.BASE_MODEL, defaults.BASE_REVISION]


def converter_commands(git: str, tag: str, dest: Path) -> list[list[str]]:
    return [
        [git, "clone", "--depth", "1", "--branch", tag, "--filter=blob:none", "--sparse",
         defaults.LLAMA_CPP_REPO, str(dest)],
        [git, "-C", str(dest), "sparse-checkout", "set", "--no-cone", *defaults.LLAMA_CPP_SPARSE_PATHS],
    ]


# ---- verification (pure) ---------------------------------------------------------------------
def parse_prefixed(output: str, prefix: str) -> str | None:
    for line in reversed(output.splitlines()):
        if line.startswith(prefix):
            return line[len(prefix):].strip()
    return None


def check_verify(info: dict[str, Any], accelerator: str, compute_cap: str | None) -> list[str]:
    """Problems with the verified train env; empty list = good."""
    problems = []
    torch_v = str(info.get("torch", ""))
    if torch_v.split("+")[0] != defaults.TORCH_VERSION:
        problems.append(f"torch is {torch_v or 'missing'}, expected {defaults.TORCH_VERSION}")
    if accelerator == "cuda":
        if not info.get("cuda_available"):
            problems.append(f"torch {torch_v} cannot see the GPU (CUDA unavailable); the CPU build may be "
                            "installed or the driver is too old")
        else:
            if not info.get("cuda_op_ok"):
                problems.append("a CUDA fp16 test operation failed")
            cap = info.get("capability") or []
            if len(cap) == 2:
                sm = f"sm_{cap[0]}{cap[1]}"
                arches = info.get("arch_list") or []
                ptx_ok = any(a.startswith("compute_") and _vtuple(a[8:]) <= _vtuple(f"{cap[0]}{cap[1]}")
                             for a in arches)
                if arches and sm not in arches and not ptx_ok:
                    problems.append(f"this torch build has no kernels for {sm} (has {', '.join(arches)})")
        if "bitsandbytes" not in info:
            problems.append(f"bitsandbytes failed to import: {info.get('bitsandbytes_error', 'not installed')}")
    if accelerator == "mps" and not info.get("mps_available"):
        problems.append("torch reports MPS unavailable (needs macOS 14+ on Apple Silicon)")
    for pin in defaults.TRAIN_PACKAGES:
        name, _, want = pin.partition("==")
        if want and name in info and info[name] != want:
            problems.append(f"{name} is {info[name]}, expected {want}")
    return problems


def env_fingerprint(dists: dict[str, str]) -> str:
    keys = ["torch", "transformers", "peft", "trl", "accelerate", "datasets", "bitsandbytes"]
    return ";".join(f"{k}={dists.get(k, '')}" for k in keys)


# ---- step status -----------------------------------------------------------------------------
def step_status(hw: dict[str, Any], paths: Paths, tag: str) -> dict[str, bool]:
    accel = hw["accelerator"]
    dists = installed_dists(paths.train_venv) if paths.train_python.exists() else {}
    treq, _ = torch_requirement(accel, hw["os"])
    marker = read_json(paths.train_venv / MARKER, default=None) if paths.train_python.exists() else None
    return {
        "venv": paths.train_python.exists(),
        "torch": requirement_met(treq, dists),
        "packages": all(requirement_met(r, dists) for r in train_requirements(accel)),
        "verify": bool(marker) and marker.get("fingerprint") == env_fingerprint(dists)
        and marker.get("accelerator") == accel,
        "model": model_complete(base_snapshot_dir(paths)),
        "converter": converter_ready(paths.llama_cpp_dir(tag)),
    }


def plan_setup(hw: dict[str, Any], paths: Paths, tag: str | None = None) -> dict[str, Any]:
    """Ordered steps with done flags, the commands they will run, and the disk they need."""
    tag = tag or defaults.LLAMA_CPP_FALLBACK_TAG
    accel = hw["accelerator"]
    uv, git = hw.get("tools", {}).get("uv"), hw.get("tools", {}).get("git")
    treq, index = torch_requirement(accel, hw["os"])
    done = step_status(hw, paths, tag)
    py = paths.train_python
    commands = {
        "venv": [venv_command(uv, paths.train_venv)],
        "torch": [pip_install_command(uv, py, [treq], index)],
        "packages": [pip_install_command(uv, py, train_requirements(accel), None,
                                         paths.train_venv / CONSTRAINTS)],
        "verify": [[str(py), "-c", "<verify script>"]],
        "model": [[str(py), "-c", "<snapshot_download>", defaults.BASE_MODEL, defaults.BASE_REVISION]],
        "converter": converter_commands(git or "git", tag, paths.llama_cpp_dir(tag)),
    }
    est = {"torch": defaults.TRAIN_VENV_GB - 1.0, "packages": 1.0, "model": defaults.BASE_DOWNLOAD_GB,
           "converter": 0.05}
    steps = [{"name": n, "title": STEP_TITLES[n], "done": done[n], "est_gb": est.get(n, 0.0),
              "commands": [" ".join(c) for c in commands[n]]}
             for n in STEPS]
    need = sum(s["est_gb"] for s in steps if not s["done"])
    return {"accelerator": accel, "torch": treq, "torch_index": index or "https://pypi.org/simple",
            "llama_cpp_tag": tag, "installer": "uv" if uv else "pip", "steps": steps,
            "todo": [s["name"] for s in steps if not s["done"]],
            "download_gb": round(need, 1), "disk_free_gb": disk_free_gb(paths.home),
            "train_python": str(py)}


# ---- subprocess with streaming log + progress ------------------------------------------------
_HINTS = [
    (re.compile(r"no space left|not enough space|disk quota|errno 28", re.IGNORECASE),
     "The disk filled up. Free space on the ftm home drive, then re-run `ftm setup`."),
    (re.compile(r"could not resolve|name or service not known|getaddrinfo|connecterror|timed out|"
                r"connection (reset|refused|aborted)|temporary failure", re.IGNORECASE),
     ("Network problem while downloading. Check the internet connection/proxy, then re-run `ftm setup` "
      "(finished steps are skipped).")),
    (re.compile(r"access is denied|permissionerror|being used by another process|winerror 32|winerror 5", re.IGNORECASE),
     ("A file in the train venv is locked or not writable. Close programs using it (other ftm jobs, "
      "editors, antivirus scans), then re-run `ftm setup`.")),
    (re.compile(r"no solution found|resolutionimpossible|conflicting dependencies|no matching distribution|"
                r"because there is no version", re.IGNORECASE),
     ("The pinned package versions could not be resolved for this platform/Python. Report this with "
      "the job log; do not change pins by hand.")),
    (re.compile(r"remote branch .* not found|couldn't find remote ref", re.IGNORECASE),
     "That llama.cpp tag does not exist upstream. Use the fallback tag from defaults.py."),
    (re.compile(r"401|403|gated|unauthorized", re.IGNORECASE),
     "Hugging Face refused the download. Check HF_TOKEN / proxy settings, then re-run `ftm setup`."),
]


def diagnose(output_tail: str) -> str:
    for pattern, hint in _HINTS:
        if pattern.search(output_tail):
            return hint
    return "See the job log for the full output, fix the cause, then re-run `ftm setup` (finished steps are skipped)."


def run_streaming(argv: list[str], ctx: Context, step: int, total: int, label: str,
                  env: dict[str, str] | None = None, cwd: Path | None = None,
                  probe: Callable[[], str] | None = None) -> tuple[int, str]:
    """Run argv, forward output to ctx.log, report progress at least every SETUP_PROGRESS_SECONDS.

    Returns (returncode, full output). Raises FtmError if the program cannot start.
    """
    kwargs: dict[str, Any] = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    ctx.log("$ " + " ".join(a if len(a) < 200 else "<script>" for a in argv))
    try:
        proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                env=env, cwd=str(cwd) if cwd else None, text=True, encoding="utf-8",
                                errors="replace", bufsize=1, **kwargs)
    except OSError as e:
        raise FtmError("SETUP_START", f"Could not start {argv[0]}: {e}",
                       hint="The program is missing or not executable; run `ftm doctor`.") from e
    lines: queue.Queue[str | None] = queue.Queue()

    def pump() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            lines.put(line.rstrip("\r\n"))
        lines.put(None)

    threading.Thread(target=pump, daemon=True).start()
    out: list[str] = []
    started = last = time.monotonic()
    finished = False
    while not finished:
        try:
            line = lines.get(timeout=1.0)
            if line is None:
                finished = True
            elif line.strip():
                out.append(line)
                ctx.log(line)
        except queue.Empty:
            pass
        now = time.monotonic()
        if now - last >= defaults.SETUP_PROGRESS_SECONDS:
            extra = f", {probe()}" if probe else ""
            ctx.progress(step, total, f"{label} ({int(now - started)} s{extra})")
            last = now
    return proc.wait(), "\n".join(out)


def _must(rc: int, out: str, code: str, what: str) -> None:
    if rc != 0:
        tail = "\n".join(out.splitlines()[-30:])
        raise FtmError(code, f"{what} failed (exit code {rc}). Last output: {tail[-600:]}",
                       hint=diagnose(tail), retryable=True, next_actions=["ftm setup"])


def _check_disk(paths: Paths, need_gb: float, what: str) -> None:
    free = disk_free_gb(paths.home)
    if free < need_gb + defaults.DISK_RESERVE_GB:
        raise FtmError("DISK", f"{what} needs about {need_gb:.1f} GB plus a {defaults.DISK_RESERVE_GB:.0f} GB "
                       f"reserve, but only {free} GB is free.",
                       hint="Free space on the ftm home drive, or move the home to another drive. "
                       + move_home_hint(paths.home, "D:/ftm") + " Then re-run `ftm setup`.",
                       next_actions=["ftm doctor"])


# ---- converter --------------------------------------------------------------------------------
def converter_ready(dest: Path) -> bool:
    return (dest / "convert_hf_to_gguf.py").is_file() and (dest / "gguf-py" / "gguf").is_dir()


def _rmtree(path: Path) -> None:
    def onerr(func: Callable[..., Any], p: str, *_: Any) -> None:  # git packs are read-only on Windows
        os.chmod(p, stat.S_IWRITE)
        func(p)

    if path.exists():
        if sys.version_info >= (3, 12):
            shutil.rmtree(path, onexc=onerr)
        else:
            shutil.rmtree(path, onerror=onerr)


def ensure_converter(paths: Paths, tag: str, log: Callable[[str], None] | None = None,
                     git: str | None = None) -> Path:
    """Sparse-checkout llama.cpp's convert_hf_to_gguf.py + gguf-py at `tag` into tools/; idempotent.

    Returns the checkout directory. Raises FtmError(NO_GIT | CONVERTER_FETCH | CONVERTER_INCOMPLETE).
    """
    dest = paths.llama_cpp_dir(tag)
    if converter_ready(dest):
        return dest
    if not re.fullmatch(r"[A-Za-z0-9._\-]+", tag or ""):
        raise FtmError("BAD_TAG", f"Invalid llama.cpp tag {tag!r}", hint=f"Use e.g. {defaults.LLAMA_CPP_FALLBACK_TAG}.")
    git = git or shutil.which("git")
    if not git:
        raise FtmError("NO_GIT", "git is needed to fetch the llama.cpp converter but is not installed.",
                       hint="Install git (https://git-scm.com/downloads), then retry.")
    say = log or (lambda m: None)
    partial = dest.with_name(dest.name + ".partial")
    _rmtree(partial)
    dest.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    for cmd in converter_commands(git, tag, partial):
        say("$ " + " ".join(cmd))
        try:
            cp = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
                                env=env, timeout=900, stdin=subprocess.DEVNULL)
        except (OSError, subprocess.TimeoutExpired) as e:
            _rmtree(partial)
            raise FtmError("CONVERTER_FETCH", f"git failed to run: {e}", hint=diagnose(str(e)), retryable=True) from e
        output = (cp.stdout or "") + (cp.stderr or "")
        for line in output.splitlines()[-20:]:
            say(line)
        if cp.returncode != 0:
            _rmtree(partial)
            raise FtmError("CONVERTER_FETCH", f"Fetching llama.cpp {tag} failed: {output.strip()[-400:]}",
                           hint=diagnose(output), retryable=True)
    if not converter_ready(partial):
        _rmtree(partial)
        raise FtmError("CONVERTER_INCOMPLETE", f"llama.cpp {tag} checkout lacks convert_hf_to_gguf.py or gguf-py/.",
                       hint="The upstream layout changed; update LLAMA_CPP_SPARSE_PATHS in defaults.py.")
    try:
        _rmtree(dest)  # an incomplete earlier checkout
        os.replace(partial, dest)
    except OSError as e:  # Windows: antivirus / indexer / an open editor holds a file in the checkout
        raise FtmError("CONVERTER_FETCH", f"Could not move the llama.cpp {tag} checkout into place: {e}",
                       hint=f"A program is holding files under {paths.tools}; close it (or wait for the antivirus "
                       "scan) and retry.", retryable=True) from e
    return dest


# ---- the setup job ----------------------------------------------------------------------------
def run(ctx: Context, paths: Paths, args: dict[str, Any]) -> dict[str, Any]:
    """Execute the setup plan; skip finished steps. Returns a summary dict for the job result."""
    hw = detect(paths.home)
    blockers = setup_blockers(hw)
    if blockers:
        b = blockers[0]
        raise FtmError(b["code"], b["message"], hint=b["hint"], next_actions=["ftm doctor"])
    if args.get("accelerator") in ("cuda", "mps", "cpu"):
        hw["accelerator"] = args["accelerator"]
    accel = hw["accelerator"]
    tag = str(args.get("llama_cpp_tag") or defaults.LLAMA_CPP_FALLBACK_TAG)
    uv = hw["tools"].get("uv")
    py = paths.train_python
    plan = plan_setup(hw, paths, tag)
    total = len(STEPS)
    report: list[dict[str, Any]] = []
    verify_info: dict[str, Any] = read_json(paths.train_venv / MARKER, default={}) or {}
    model_dir = base_snapshot_dir(paths)
    paths.home.mkdir(parents=True, exist_ok=True)

    for i, step in enumerate(plan["steps"], 1):
        name = step["name"]
        t0 = time.monotonic()
        # re-check: an earlier step may have changed what is installed (e.g. torch upgrade)
        done = step_status(hw, paths, tag)[name] if name in ("verify", "packages") and i > 1 else step["done"]
        if done:
            ctx.progress(i, total, f"{step['title']}: already done")
            report.append({"name": name, "status": "skipped"})
            continue
        ctx.progress(i - 1, total, f"{step['title']}...")
        label = step["title"]
        if name == "venv":
            if paths.train_venv.exists() and not py.exists():
                _rmtree(paths.train_venv)  # half-created venv from an interrupted run
            rc, out = run_streaming(venv_command(uv, paths.train_venv), ctx, i, total, label, env=install_env())
            _must(rc, out, "SETUP_VENV", label)
        elif name == "torch":
            _check_disk(paths, defaults.TRAIN_VENV_GB - 1.0, "Installing PyTorch")
            treq, index = torch_requirement(accel, hw["os"])
            rc, out = run_streaming(pip_install_command(uv, py, [treq], index), ctx, i, total, label,
                                    env=install_env(), probe=lambda: f"venv {dir_size(paths.train_venv) / 1024**3:.1f} GB")
            _must(rc, out, "SETUP_TORCH", label)
        elif name == "packages":
            _check_disk(paths, 1.0, "Installing the training stack")
            treq, _ = torch_requirement(accel, hw["os"])
            constraints = paths.train_venv / CONSTRAINTS
            constraints.write_text(treq + "\n", encoding="utf-8")
            rc, out = run_streaming(pip_install_command(uv, py, train_requirements(accel), None, constraints),
                                    ctx, i, total, label, env=install_env())
            _must(rc, out, "SETUP_PACKAGES", label)
        elif name == "verify":
            rc, out = run_streaming([str(py), "-c", VERIFY_CODE], ctx, i, total, label, env=install_env())
            raw = parse_prefixed(out, VERIFY_PREFIX)
            if rc != 0 or raw is None:
                _must(rc or 1, out, "SETUP_VERIFY", label)
            info = json.loads(raw or "{}")
            problems = check_verify(info, accel, hw.get("compute_capability"))
            if problems:
                raise FtmError("SETUP_VERIFY", "The training environment is broken: " + "; ".join(problems),
                               hint="Re-run `ftm setup`; if it persists, delete <home>/train-venv and run it "
                               "again (the model download is kept).", retryable=True, next_actions=["ftm setup"])
            verify_info = {"verified": now_iso(), "accelerator": accel,
                           "fingerprint": env_fingerprint(installed_dists(paths.train_venv)), **info}
            write_json(paths.train_venv / MARKER, verify_info)
        elif name == "model":
            _check_disk(paths, defaults.BASE_DOWNLOAD_GB, "Downloading the base model")
            repo_dir = paths.hf_home / "hub" / ("models--" + defaults.BASE_MODEL.replace("/", "--"))
            rc, out = run_streaming(model_command(py), ctx, i, total, label, env=model_env(paths),
                                    probe=lambda d=repo_dir: f"{dir_size(d) / 1024**3:.2f} GB downloaded")
            _must(rc, out, "SETUP_MODEL", label)
            got = parse_prefixed(out, MODEL_PREFIX)
            if got:
                model_dir = Path(got)
            if not model_complete(model_dir):
                raise FtmError("SETUP_MODEL", f"The base model download at {model_dir} is incomplete.",
                               hint="Re-run `ftm setup` to resume the download.", retryable=True)
        elif name == "converter":
            conv = ensure_converter(paths, tag, log=ctx.log, git=hw["tools"].get("git"))
            # the converter imports torch/transformers/gguf-py: prove it starts in the train venv
            rc, out = run_streaming([str(py), str(conv / "convert_hf_to_gguf.py"), "--help"], ctx, i, total,
                                    label, env=install_env(), cwd=conv)
            if rc != 0:
                raise FtmError("SETUP_CONVERTER", f"llama.cpp {tag} convert_hf_to_gguf.py does not start in the "
                               f"train venv: {out.strip()[-500:]}",
                               hint="A converter dependency is missing from the train venv; report this with the "
                               "job log (TRAIN_PACKAGES may need the package).", retryable=False)
        report.append({"name": name, "status": "done", "seconds": round(time.monotonic() - t0, 1)})
        ctx.progress(i, total, f"{step['title']}: done")

    return {
        "accelerator": accel, "train_python": str(py), "steps": report,
        "ran": [s["name"] for s in report if s["status"] == "done"],
        "torch": verify_info.get("torch"), "cuda_available": verify_info.get("cuda_available"),
        "device_name": verify_info.get("device_name"),
        "versions": {k: verify_info.get(k) for k in ("transformers", "peft", "trl", "accelerate", "datasets",
                                                       "bitsandbytes")},
        "model_dir": str(model_dir), "converter_dir": str(paths.llama_cpp_dir(tag)), "llama_cpp_tag": tag,
        "disk_free_gb": disk_free_gb(paths.home),
    }
