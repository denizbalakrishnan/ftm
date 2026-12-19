"""Detached background jobs (ARCHITECTURE §6).

`start_job` writes `<home>/jobs/<id>.json` (status `queued`) and spawns
`<python> -m ftm.worker <job json>` fully detached, with stdout/stderr going to `<home>/jobs/<id>.log`.
After that the worker owns the record (see `JobContext`); the CLI only reads it, except
`cancel_job`, which kills the process tree first and then writes the final status itself.

Light-env safe: stdlib only, never imports torch.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from . import defaults
from .paths import Paths, round_name
from .project import JOB_STATES, Project
from .util import FtmError, age_seconds, now_iso, read_json, stamp, write_json

KINDS = ("train", "export", "eval", "setup", "selftest")
HEAVY_KINDS = ("train", "export", "eval", "setup")  # only one of these may run at a time
ACTIVE = ("queued", "running")
TERMINAL = ("done", "failed", "cancelled")
ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
# A pid that is alive but cannot be verified as the job's process (no readable token) counts as the job
# only while the heartbeat is younger than this many STALE_SECONDS (see compute_stale).
UNVERIFIED_STALE_FACTOR = 3

# Windows: os.replace() onto a file another process has open fails with PermissionError, and a
# reader can hit the file mid-replace. Both sides retry briefly (implementation detail, not a tunable).
_IO_RETRIES = 60
_IO_RETRY_SLEEP = 0.05

_DETACHED_PROCESS = 0x00000008
_CREATE_NEW_PROCESS_GROUP = 0x00000200
_CREATE_BREAKAWAY_FROM_JOB = 0x01000000
_CREATE_NO_WINDOW = 0x08000000


# ---- job records (I/O with Windows-safe retries) -----------------------------------------------
def job_path(paths: Paths, job_id: str) -> Path:
    if not ID_RE.match(job_id or ""):
        raise FtmError("BAD_JOB_ID", f"Invalid job id {job_id!r}",
                       hint="Use an id exactly as printed by `ftm job list`.")
    return paths.jobs / f"{job_id}.json"


def log_path(paths: Paths, job_id: str) -> Path:
    return job_path(paths, job_id).with_suffix(".log")


def load_job_file(path: Path) -> dict[str, Any]:
    """Read a job record, retrying transient Windows sharing violations."""
    last: Exception | None = None
    bad_json = 0
    for _ in range(_IO_RETRIES):
        try:
            job = read_json(path)
            if job is None:
                raise FileNotFoundError(str(path))
            return job
        except FileNotFoundError:
            raise
        except PermissionError as e:
            last = e
        except json.JSONDecodeError as e:  # writes are atomic, so this is real corruption after a retry
            last = e
            bad_json += 1
            if bad_json >= 3:
                break
        time.sleep(_IO_RETRY_SLEEP)
    raise FtmError("JOB_IO", f"Cannot read job record {path}: {last}",
                   hint="Another process keeps the file locked (antivirus/indexer?). Retry in a moment.",
                   retryable=True)


def save_job_file(path: Path, job: dict[str, Any]) -> None:
    """Atomically replace a job record, retrying transient Windows sharing violations."""
    last: Exception | None = None
    for _ in range(_IO_RETRIES):
        try:
            write_json(path, job)
            return
        except PermissionError as e:
            last = e
            time.sleep(_IO_RETRY_SLEEP)
    raise FtmError("JOB_IO", f"Cannot write job record {path}: {last}",
                   hint="Another process keeps the file locked (antivirus/indexer?). Retry in a moment.",
                   retryable=True)


def _load(paths: Paths, job_id: str) -> dict[str, Any]:
    p = job_path(paths, job_id)
    try:
        return load_job_file(p)
    except FileNotFoundError:
        raise FtmError("NO_JOB", f"No job {job_id!r} in {paths.jobs}",
                       hint="List jobs with `ftm job list`.", next_actions=["ftm job list"]) from None


# ---- process helpers -----------------------------------------------------------------------------
def pid_alive(pid: int | None) -> bool:
    """True if a process with this pid exists and has not exited (no psutil needed)."""
    if not pid or pid <= 0:
        return False
    if sys.platform == "win32":
        return _pid_alive_windows(int(pid))
    try:  # reap our own zombie children first so they don't look alive
        done, _ = os.waitpid(int(pid), os.WNOHANG)
        if done:
            return False
    except ChildProcessError:
        pass
    except OSError:
        pass
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # exists, owned by someone else
    return True


def _pid_alive_windows(pid: int) -> bool:
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    k32.GetExitCodeProcess.restype = wintypes.BOOL
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.restype = wintypes.BOOL
    process_query_limited_information = 0x1000
    still_active = 259
    handle = k32.OpenProcess(process_query_limited_information, False, pid)
    if not handle:
        return ctypes.get_last_error() == 5  # ERROR_ACCESS_DENIED: exists but not ours
    try:
        code = wintypes.DWORD()
        if not k32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return True
        return code.value == still_active
    finally:
        k32.CloseHandle(handle)


def process_token(pid: int | None) -> str | None:
    """Identity of the process that currently holds `pid` (its start time), or None if unknown.

    Pids are recycled (quickly on Windows, and always after a reboot), so a job record keeps the
    token of each process it started; a live pid with a different token is somebody else's process
    and must neither count as the job being alive nor be killed by `cancel_job`.
    """
    if not pid or pid <= 0:
        return None
    try:
        if sys.platform == "win32":
            return _process_token_windows(int(pid))
        if sys.platform.startswith("linux"):
            stat = Path(f"/proc/{int(pid)}/stat").read_text(encoding="utf-8", errors="replace")
            return stat.rsplit(")", 1)[1].split()[19]  # field 22 = starttime (ticks since boot)
        # macOS / BSD: no /proc; `ps -o lstart=` prints the process start time (empty, exit 1 if gone)
        out = subprocess.run(["ps", "-o", "lstart=", "-p", str(int(pid))], stdin=subprocess.DEVNULL,
                             capture_output=True, text=True, timeout=10, check=False)
        tok = " ".join(out.stdout.split()) if out.returncode == 0 else ""
        return tok or None
    except (OSError, IndexError, ValueError, subprocess.SubprocessError):
        return None


def _process_token_windows(pid: int) -> str | None:
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
    k32.GetProcessTimes.restype = wintypes.BOOL
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.restype = wintypes.BOOL
    handle = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return None
    try:
        created, exited, kernel, user = (wintypes.FILETIME() for _ in range(4))
        if not k32.GetProcessTimes(handle, ctypes.byref(created), ctypes.byref(exited),
                                   ctypes.byref(kernel), ctypes.byref(user)):
            return None
        return str((created.dwHighDateTime << 32) | created.dwLowDateTime)
    finally:
        k32.CloseHandle(handle)


def _job_procs(job: dict[str, Any]) -> list[tuple[int, str | None]]:
    """(pid, token) of the worker first, then the launcher (on Windows a venv python.exe is a redirector)."""
    procs: list[tuple[int, str | None]] = []
    for key, tok_key in (("pid", "pid_token"), ("launcher_pid", "launcher_token")):
        p = job.get(key)
        if isinstance(p, int) and p > 0 and p not in [q for q, _ in procs]:
            procs.append((p, job.get(tok_key)))
    return procs


def _job_pids(job: dict[str, Any]) -> list[int]:
    return [p for p, _ in _job_procs(job)]


def proc_liveness(pid: int, token: str | None) -> bool | None:
    """True: alive and verified as the recorded process. False: gone, or another process holds the pid.
    None: something holds the pid but it cannot be verified (no token recorded, or its token is
    unreadable, e.g. Windows ACCESS_DENIED for a SYSTEM / other-user process)."""
    if not pid_alive(pid):
        return False
    current = process_token(pid) if token else None
    if token and current is not None:
        return current == token
    return None


def proc_alive(pid: int, token: str | None) -> bool:
    """pid_alive, and (when the record knows the process's token) still the same process."""
    return proc_liveness(pid, token) is not False


def job_liveness(job: dict[str, Any]) -> bool | None:
    """True if any of the job's processes is verified alive, None if one only looks alive, else False."""
    states = [proc_liveness(p, t) for p, t in _job_procs(job)]
    if True in states:
        return True
    return None if None in states else False


def job_alive(job: dict[str, Any]) -> bool:
    return any(proc_alive(p, t) for p, t in _job_procs(job))


def _spawn(argv: list[str], env: dict[str, str], cwd: Path, log_file: Path) -> int:
    """Start argv fully detached from this process; return its pid."""
    with open(log_file, "ab") as log_f:
        kw: dict[str, Any] = {"stdin": subprocess.DEVNULL, "stdout": log_f, "stderr": subprocess.STDOUT,
                              "env": env, "cwd": str(cwd), "close_fds": True}
        if sys.platform == "win32":
            base = _DETACHED_PROCESS | _CREATE_NEW_PROCESS_GROUP
            try:
                proc = subprocess.Popen(argv, creationflags=base | _CREATE_BREAKAWAY_FROM_JOB, **kw)
            except OSError:
                # The job object we run in forbids breakaway (ERROR_ACCESS_DENIED); still detach.
                proc = subprocess.Popen(argv, creationflags=base, **kw)
        else:
            proc = subprocess.Popen(argv, start_new_session=True, **kw)
    return proc.pid


def _kill_tree(pid: int) -> None:
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], stdin=subprocess.DEVNULL,
                       capture_output=True, timeout=60, creationflags=_CREATE_NO_WINDOW, check=False)
        return
    try:
        os.killpg(pid, signal.SIGTERM)  # start_new_session=True made the worker a group leader
    except (ProcessLookupError, PermissionError):
        try:
            os.kill(pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            return
    deadline = time.monotonic() + defaults.CANCEL_GRACE_SECONDS
    while time.monotonic() < deadline and pid_alive(pid):
        time.sleep(0.1)
    if pid_alive(pid):
        try:
            os.killpg(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass


# ---- pure status logic -------------------------------------------------------------------------
def compute_stale(job: dict[str, Any], alive: bool | None) -> bool:
    """§6: a `running` job is stale when its heartbeat is older than STALE_SECONDS and its pid is gone.

    A `queued` job is stale when its process was spawned and is gone (it died before the worker
    could even mark it running, e.g. an import error in the train venv), or when it was never
    spawned and is older than STALE_SECONDS.

    `alive=None` means a process holds the pid but cannot be verified as the job's (see
    proc_liveness): the job is then stale once its heartbeat (or creation, if never started) is
    older than UNVERIFIED_STALE_FACTOR * STALE_SECONDS, so a recycled pid cannot block forever.
    """
    status = job.get("status")
    if status not in ACTIVE or alive:
        return False
    if alive is None:
        ts = job.get("heartbeat") or job.get("started") or job.get("created")
        return age_seconds(ts) > UNVERIFIED_STALE_FACTOR * defaults.STALE_SECONDS
    if status == "running":
        return age_seconds(job.get("heartbeat") or job.get("started")) > defaults.STALE_SECONDS
    if _job_pids(job):
        return True
    return age_seconds(job.get("created")) > defaults.STALE_SECONDS


def view(job: dict[str, Any], alive: bool | None) -> dict[str, Any]:
    """The record as reported to callers: adds alive / stale / heartbeat_age_s; stale -> status 'stale'.

    `alive` is reported as a bool; `alive_unverified` is True when the pid could not be verified."""
    out = dict(job)
    stale = compute_stale(job, alive)
    hb = job.get("heartbeat")
    out["alive"] = alive is not False
    out["alive_unverified"] = alive is None
    out["stale"] = stale
    out["heartbeat_age_s"] = round(age_seconds(hb), 1) if hb else None
    if stale:
        out["recorded_status"] = job.get("status")
        out["status"] = "stale"
        out["error"] = job.get("error") or {
            "code": "STALE",
            "message": "The job's process is gone without writing a final status.",
            "hint": "It was killed (reboot, out of memory, closed session) or failed at startup; read the "
                    "log tail, then `ftm job cancel <id>` to release the project and retry.",
            "retryable": True,
        }
    return out


def new_job_id(kind: str, project: str | None = None, round: int | None = None) -> str:
    parts = [kind]
    if project:
        parts.append(project)
    if round is not None:
        parts.append(round_name(round))
    parts.append(stamp())
    return "-".join(parts)


# ---- public API ------------------------------------------------------------------------------------
def job_status(paths: Paths, job_id: str) -> dict[str, Any]:
    job = _load(paths, job_id)
    alive = job_liveness(job)
    if not alive and job.get("status") in ACTIVE:
        job = _load(paths, job_id)  # it may have finished between the read and the liveness check
        alive = job_liveness(job) if job.get("status") in ACTIVE else False
    return view(job, alive)


def list_jobs(paths: Paths, project: str | None = None) -> list[dict[str, Any]]:
    """All job records (newest first), optionally only one project's."""
    if not paths.jobs.exists():
        return []
    out = []
    for p in paths.jobs.glob("*.json"):
        try:
            job = load_job_file(p)
        except (FileNotFoundError, FtmError, OSError, ValueError):
            continue
        if not isinstance(job, dict) or (project and job.get("project") != project):
            continue
        out.append(view(job, job_liveness(job) if job.get("status") in ACTIVE else False))
    out.sort(key=lambda j: j.get("created") or "", reverse=True)
    return out


def running_heavy_jobs(paths: Paths, exclude: str | None = None) -> list[dict[str, Any]]:
    return [j for j in list_jobs(paths)
            if j.get("kind") in HEAVY_KINDS and j.get("status") in ACTIVE and j.get("id") != exclude]


def assert_idle(paths: Paths, exclude: str | None = None) -> None:
    busy = running_heavy_jobs(paths, exclude)
    if busy:
        j = busy[0]
        prog = j.get("progress") or {}
        raise FtmError(
            "BUSY", f"Another heavy job is still {j['status']}: {j['id']} ({prog.get('message', '')}).",
            hint="Only one train/export/eval/setup job can use the GPU and disk at a time. Wait for it, "
                 "or cancel it if it is not wanted.",
            retryable=True, next_actions=[f"ftm job wait {j['id']}", f"ftm job cancel {j['id']}"],
        )


def start_job(paths: Paths, kind: str, project: str | None = None, round: int | None = None,
              args: dict[str, Any] | None = None, python: str | Path | None = None,
              job_id: str | None = None) -> dict[str, Any]:
    """Write the job record and spawn the detached worker. Returns the job record (status queued)."""
    if kind not in KINDS:
        raise FtmError("BAD_ARGS", f"Unknown job kind {kind!r}", hint=f"Use one of {', '.join(KINDS)}.")
    if kind in JOB_STATES and (not project or round is None):
        raise FtmError("BAD_ARGS", f"A {kind} job needs a project and a round.")
    args = dict(args or {})
    try:
        json.dumps(args)
    except (TypeError, ValueError) as e:
        raise FtmError("BAD_ARGS", f"Job args are not JSON-serialisable: {e}") from e
    if kind in HEAVY_KINDS:
        assert_idle(paths, exclude=job_id)

    if python is None:
        python = sys.executable if kind in ("setup", "selftest") else paths.train_python
    python = Path(python)
    if not python.exists():
        raise FtmError("NO_TRAIN_ENV", f"Python interpreter not found: {python}",
                       hint="The training environment is missing or broken; run `ftm setup` and wait for it.",
                       next_actions=["ftm setup"])

    paths.jobs.mkdir(parents=True, exist_ok=True)
    jid = job_id or new_job_id(kind, project, round)
    jpath = job_path(paths, jid)
    n = 1
    while True:  # reserve a unique file name (several jobs may start within one second)
        try:
            with open(jpath, "x", encoding="utf-8"):
                pass
            break
        except FileExistsError:
            if job_id:
                raise FtmError("BAD_ARGS", f"Job {job_id} already exists.") from None
            n += 1
            jid = f"{new_job_id(kind, project, round)}-{n}"
            jpath = job_path(paths, jid)
    lpath = jpath.with_suffix(".log")
    job: dict[str, Any] = {
        "id": jid, "kind": kind, "project": project, "round": round, "args": args, "status": "queued",
        "pid": None, "launcher_pid": None, "pid_token": None, "launcher_token": None, "python": str(python), "created": now_iso(), "started": None,
        "ended": None, "heartbeat": None, "progress": {"step": 0, "total": None, "message": "queued"},
        "result": {}, "error": None, "log": str(lpath),
    }
    save_job_file(jpath, job)
    argv = [str(python), "-m", "ftm.worker", str(jpath)]
    try:
        launcher = _spawn(argv, paths.worker_env(), paths.home, lpath)
    except OSError as e:
        job.update(status="failed", ended=now_iso(), error={
            "code": "SPAWN_FAILED", "message": f"Could not start the worker: {e}",
            "hint": f"Check that {python} runs (`{python} -c \"import sys\"`); re-run `ftm setup` if not.",
            "retryable": True})
        save_job_file(jpath, job)
        raise FtmError("SPAWN_FAILED", f"Could not start the {kind} worker: {e}",
                       hint=job["error"]["hint"], retryable=True) from e
    # The worker waits for this field before taking ownership of the record, so this write never races.
    job["launcher_token"] = process_token(launcher)
    job["launcher_pid"] = launcher
    save_job_file(jpath, job)
    return job


def wait_job(paths: Paths, job_id: str, timeout_s: float = defaults.WAIT_DEFAULT_SECONDS,
             poll: float = defaults.WAIT_POLL_SECONDS) -> dict[str, Any]:
    """Block until the job is done/failed/cancelled/stale or timeout_s passes (then status is still
    queued/running with its progress). Adds `waited_s` and `timed_out`."""
    t0 = time.monotonic()
    poll = max(0.1, float(poll))
    while True:
        st = job_status(paths, job_id)
        waited = time.monotonic() - t0
        if st["status"] not in ACTIVE:
            st.update(waited_s=round(waited, 1), timed_out=False)
            return st
        if waited >= timeout_s:
            st.update(waited_s=round(waited, 1), timed_out=True)
            return st
        time.sleep(min(poll, max(0.0, timeout_s - waited)))


def cancel_job(paths: Paths, job_id: str) -> dict[str, Any]:
    """Kill the job's process tree, mark it cancelled and release its project. No-op when finished."""
    job = _load(paths, job_id)
    if job.get("status") in TERMINAL:
        st = view(job, False)
        st["cancelled_now"] = False
        return st
    # never a recycled pid; an unverifiable one only while the job's heartbeat is still fresh
    stale = compute_stale(job, None)
    procs = [(p, t) for p, t in _job_procs(job) if (lv := proc_liveness(p, t)) or (lv is None and not stale)]
    pids = [p for p, _ in procs]
    for pid in pids:
        _kill_tree(pid)
    deadline = time.monotonic() + 2 * defaults.CANCEL_GRACE_SECONDS
    while time.monotonic() < deadline and any(proc_alive(p, t) for p, t in procs):
        time.sleep(0.1)
    still = [p for p, t in procs if proc_alive(p, t)]
    job = _load(paths, job_id)  # the worker may have finished on its own meanwhile
    cancelled_now = job.get("status") in ACTIVE
    if cancelled_now:
        job.update(status="cancelled", ended=now_iso(), error={
            "code": "CANCELLED", "message": "Cancelled by the user.",
            "hint": "Nothing was kept from this run; start it again when ready.", "retryable": True})
        save_job_file(job_path(paths, job_id), job)
        try:
            release_project(paths, job, ok=False, detail="cancelled")
        except FtmError:
            pass
    st = view(job, bool(still))
    st["cancelled_now"] = cancelled_now
    st["killed_pids"] = [p for p in pids if p not in still]
    if still:
        st["warning"] = f"Process(es) {still} did not exit; end them in Task Manager / `kill -9`."
    return st


def tail_log(paths: Paths, job_id: str, n: int = 40) -> str:
    """Last n lines of the job's log ('' if there is none)."""
    p = log_path(paths, job_id)
    if not p.exists() or n <= 0:
        return ""
    with open(p, "rb") as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        f.seek(max(0, size - 256 * 1024))
        data = f.read()
    lines = data.decode("utf-8", errors="replace").replace("\r\n", "\n").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines[-n:])


def keeps_state(job: dict[str, Any]) -> bool:
    """Jobs that return the project to the state it had before them instead of advancing it."""
    kind, args = job.get("kind"), job.get("args") or {}
    return bool((kind == "train" and args.get("smoke")) or (kind == "export" and args.get("reexport"))
                or (kind == "eval" and args.get("champion_reeval")))


def other_round(job: dict[str, Any]) -> int | None:
    """The round a job ran for when it is not the project's current one (champion re-eval), else None."""
    if job.get("kind") == "eval" and (job.get("args") or {}).get("champion_reeval"):
        r = job.get("round")
        return int(r) if isinstance(r, int) else -1
    return None


def release_project(paths: Paths, job: dict[str, Any], ok: bool, detail: str = "") -> str | None:
    """End the project's job state (Project.end_job) if this job still owns it. Returns the new state."""
    kind, name = job.get("kind"), job.get("project")
    if kind not in JOB_STATES or not name:
        return None
    pp = paths.project(name)
    proj = Project.load(pp)
    running, _ = JOB_STATES[kind]
    if proj.active_job != job.get("id") or proj.state != running:
        return None  # the CLI has not recorded this job yet, or someone already moved the state on
    if ok and keeps_state(job):
        # smoke: a pipeline check on a tiny stand-in model, not this round's adapter; advancing to
        # `trained` would let `ftm export` merge it into the real base model and fail.
        # reexport: a missing Ollama model was rebuilt; the round's eval/judge/rating results stay valid.
        # champion_reeval: the champion was re-evaluated on the current exam; the round goes on where it was.
        proj.set_state(proj.pre_job_state or "data_built",
                       f"{kind} job done {detail}".strip() + " (state unchanged)")
        proj.active_job = None
        proj.pre_job_state = None
    else:
        proj.end_job(kind, ok, detail, error=job.get("error"), job_id=job.get("id"), other_round=other_round(job))
    proj.save(pp)
    return proj.state


# ---- inside the worker --------------------------------------------------------------------------
class JobContext:
    """What worker code (train/export/eval/setup) gets: progress(), log(), and a heartbeat.

    `JobContext(None)` is an in-memory context for calling a module's run() directly in tests.
    """

    def __init__(self, path: Path | None, job: dict[str, Any] | None = None,
                 heartbeat_s: float = defaults.HEARTBEAT_SECONDS):
        self.path = Path(path) if path else None
        if job is None:
            job = load_job_file(self.path) if self.path else {"id": "inline", "kind": "inline", "args": {}}
        self.job: dict[str, Any] = job
        self.heartbeat_s = heartbeat_s
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_write = 0.0

    @property
    def job_id(self) -> str:
        return str(self.job.get("id"))

    @property
    def kind(self) -> str:
        return str(self.job.get("kind"))

    @property
    def args(self) -> dict[str, Any]:
        return self.job.get("args") or {}

    def log(self, msg: str) -> None:
        print(f"[{now_iso()}] {msg}", file=sys.stderr, flush=True)

    def progress(self, step: float, total: float | None = None, message: str = "") -> None:
        with self._lock:
            self.job["progress"] = {"step": step, "total": total, "message": message}
            self.job["heartbeat"] = now_iso()
            due = time.monotonic() - self._last_write >= defaults.JOB_PROGRESS_WRITE_SECONDS
            if due or (total is not None and step >= total):
                self._write_locked()
                self.log(f"progress {step}/{total if total is not None else '?'} {message}".rstrip())

    def heartbeat(self) -> None:
        with self._lock:
            self.job["heartbeat"] = now_iso()
            self._write_locked()

    def mark_running(self) -> None:
        with self._lock:
            self.job.update(status="running", pid=os.getpid(), pid_token=process_token(os.getpid()),
                            started=now_iso(), heartbeat=now_iso())
            if not self.job.get("launcher_pid"):
                self.job["launcher_pid"] = os.getpid()
                self.job["launcher_token"] = self.job["pid_token"]
            self._write_locked()

    def start_heartbeat(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._beat, name="ftm-heartbeat", daemon=True)
        self._thread.start()

    def stop_heartbeat(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None

    def finish(self, status: str, result: dict[str, Any] | None = None,
               error: dict[str, Any] | None = None) -> None:
        self.stop_heartbeat()
        with self._lock:
            self.job.update(status=status, ended=now_iso(), heartbeat=now_iso(), error=error)
            if result is not None:
                self.job["result"] = result
            self._write_locked()

    def _beat(self) -> None:
        while not self._stop.wait(self.heartbeat_s):
            try:
                self.heartbeat()
            except Exception as e:  # noqa: BLE001 - never let a transient write error kill the heartbeat
                self.log(f"heartbeat write failed: {e}")

    def _write_locked(self) -> None:
        self._last_write = time.monotonic()
        if self.path is not None:
            save_job_file(self.path, self.job)


def wait_for_launch(path: Path) -> dict[str, Any]:
    """Worker side of the hand-over: wait until start_job has recorded the launcher pid."""
    deadline = time.monotonic() + defaults.JOB_LAUNCH_WAIT_SECONDS
    job = load_job_file(path)
    while not job.get("launcher_pid") and job.get("status") == "queued" and time.monotonic() < deadline:
        time.sleep(0.05)
        job = load_job_file(path)
    return job
