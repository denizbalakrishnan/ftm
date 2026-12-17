"""Tests for ftm.jobs and ftm.worker: real detached spawns of the `selftest` kind (light env only)."""

from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from ftm import defaults, jobs, worker
from ftm.paths import ENGINE_SRC, Paths
from ftm.project import Project
from ftm.util import FtmError, now_iso, read_json, write_json

pytestmark = pytest.mark.filterwarnings("ignore::ResourceWarning")

WAIT = 90  # generous: a cold Python start on Windows with antivirus can take seconds


def _paths(tmp_path: Path) -> Paths:
    p = Paths(tmp_path / "home")
    p.jobs.mkdir(parents=True, exist_ok=True)
    return p


def _old_iso(seconds: float) -> str:
    t = dt.datetime.now(dt.UTC) - dt.timedelta(seconds=seconds)
    return t.replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _dead_pid() -> int:
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    return p.pid


def _fake_job(paths: Paths, jid: str, **fields) -> Path:
    job = {"id": jid, "kind": "train", "project": None, "round": 1, "args": {}, "status": "running",
           "pid": None, "launcher_pid": None, "created": now_iso(), "started": now_iso(), "ended": None,
           "heartbeat": now_iso(), "progress": {"step": 1, "total": 10, "message": "x"}, "result": {},
           "error": None, "log": str(paths.jobs / f"{jid}.log")}
    job.update(fields)
    path = paths.jobs / f"{jid}.json"
    write_json(path, job)
    return path


def _wait_until(pred, timeout: float = WAIT, step: float = 0.1) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(step)
    return False


def _make_project(paths: Paths, name: str, state: str, active_job: str | None, pre: str | None) -> None:
    pp = paths.project(name)
    proj = Project(name=name, state=state, round=1, active_job=active_job, pre_job_state=pre)
    proj.save(pp)


# ---- pure logic -------------------------------------------------------------------------------------
def test_compute_stale_rules():
    running = {"status": "running", "pid": 123, "heartbeat": _old_iso(1000)}
    assert jobs.compute_stale(running, alive=False) is True
    assert jobs.compute_stale(running, alive=True) is False
    fresh = {**running, "heartbeat": now_iso()}
    assert jobs.compute_stale(fresh, alive=False) is False  # contract: heartbeat must also be old
    assert jobs.compute_stale({"status": "done", "pid": 1}, alive=False) is False
    # queued: spawned process vanished before marking running -> stale at once
    assert jobs.compute_stale({"status": "queued", "launcher_pid": 5, "created": now_iso()}, alive=False)
    # queued, never spawned: only once old
    assert not jobs.compute_stale({"status": "queued", "created": now_iso()}, alive=False)
    assert jobs.compute_stale({"status": "queued", "created": _old_iso(1000)}, alive=False)


def test_view_marks_stale_status_and_error():
    v = jobs.view({"id": "a", "status": "running", "pid": 1, "heartbeat": _old_iso(999)}, alive=False)
    assert v["status"] == "stale" and v["stale"] and v["recorded_status"] == "running"
    assert v["error"]["code"] == "STALE" and v["error"]["hint"]
    ok = jobs.view({"id": "a", "status": "running", "pid": 1, "heartbeat": now_iso()}, alive=True)
    assert ok["status"] == "running" and ok["stale"] is False and ok["heartbeat_age_s"] < 5


def test_new_job_id_format():
    assert jobs.new_job_id("train", "notes2json", 1).startswith("train-notes2json-r001-")
    assert jobs.new_job_id("setup").startswith("setup-2")


def test_pid_alive():
    assert jobs.pid_alive(os.getpid())
    assert not jobs.pid_alive(_dead_pid())
    assert not jobs.pid_alive(None)
    assert not jobs.pid_alive(0)


def test_bad_and_missing_job_ids(tmp_path):
    paths = _paths(tmp_path)
    with pytest.raises(FtmError) as e:
        jobs.job_status(paths, "../../etc/passwd")
    assert e.value.code == "BAD_JOB_ID"
    with pytest.raises(FtmError) as e:
        jobs.job_status(paths, "nope-123")
    assert e.value.code == "NO_JOB"


def test_start_job_validation(tmp_path):
    paths = _paths(tmp_path)
    with pytest.raises(FtmError) as e:
        jobs.start_job(paths, "bogus")
    assert e.value.code == "BAD_ARGS"
    with pytest.raises(FtmError) as e:
        jobs.start_job(paths, "train", None, None, {})
    assert e.value.code == "BAD_ARGS"
    with pytest.raises(FtmError) as e:  # default python for train = <home>/train-venv, missing here
        jobs.start_job(paths, "train", "proj", 1, {})
    assert e.value.code == "NO_TRAIN_ENV" and "ftm setup" in e.value.hint
    with pytest.raises(FtmError) as e:
        jobs.start_job(paths, "selftest", args={"x": object()}, python=sys.executable)
    assert e.value.code == "BAD_ARGS"


# ---- JobContext ---------------------------------------------------------------------------------
def test_jobcontext_heartbeat_thread_and_progress(tmp_path):
    paths = _paths(tmp_path)
    path = _fake_job(paths, "hb-1", status="queued", heartbeat=None, launcher_pid=os.getpid())
    ctx = jobs.JobContext(path, heartbeat_s=0.2)
    ctx.mark_running()
    first = read_json(path)
    assert first["status"] == "running" and first["pid"] == os.getpid()
    ctx.start_heartbeat()
    try:
        assert _wait_until(lambda: read_json(path)["heartbeat"] != first["heartbeat"], timeout=5)
    finally:
        ctx.stop_heartbeat()
    ctx.progress(3, 3, "last step")  # final step is always written, never throttled
    assert read_json(path)["progress"] == {"step": 3, "total": 3, "message": "last step"}
    ctx.finish("done", result={"a": 1})
    rec = read_json(path)
    assert rec["status"] == "done" and rec["result"] == {"a": 1} and rec["ended"]


def test_jobcontext_inline_needs_no_file():
    ctx = jobs.JobContext(None)
    ctx.progress(1, 2, "half")
    ctx.heartbeat()
    ctx.finish("done", result={})
    assert ctx.job["status"] == "done" and ctx.job["progress"]["step"] == 1


# ---- worker in-process: project state hand-off -------------------------------------------------
def test_worker_success_sets_post_job_state(tmp_path, monkeypatch):
    paths = _paths(tmp_path)
    jid = "export-demo-r001-x"
    _make_project(paths, "demo", "exporting", jid, "trained")
    path = _fake_job(paths, jid, kind="export", project="demo", status="queued", launcher_pid=os.getpid())
    monkeypatch.setattr(worker, "dispatch", lambda ctx, p, job: {"chosen_quant": "Q8_0"})
    assert worker.main([str(path)]) == 0
    rec = read_json(path)
    assert rec["status"] == "done" and rec["result"] == {"chosen_quant": "Q8_0"} and rec["error"] is None
    proj = Project.load(paths.project("demo"))
    assert proj.state == "exported" and proj.active_job is None


def test_worker_failure_restores_pre_job_state(tmp_path, monkeypatch):
    paths = _paths(tmp_path)
    jid = "train-demo-r001-x"
    _make_project(paths, "demo", "training", jid, "data_built")
    path = _fake_job(paths, jid, kind="train", project="demo", status="queued", launcher_pid=os.getpid())

    def boom(ctx, p, job):
        raise FtmError("OOM", "out of memory", hint="lower seq_len", retryable=True)

    monkeypatch.setattr(worker, "dispatch", boom)
    assert worker.main([str(path)]) == 1
    rec = read_json(path)
    assert rec["status"] == "failed"
    assert rec["error"] == {"code": "OOM", "message": "out of memory", "hint": "lower seq_len", "retryable": True}
    proj = Project.load(paths.project("demo"))
    assert proj.state == "data_built" and proj.active_job is None


def test_worker_leaves_project_alone_when_it_does_not_own_it(tmp_path, monkeypatch):
    paths = _paths(tmp_path)
    _make_project(paths, "demo", "data_built", None, None)  # CLI has not recorded the job yet
    path = _fake_job(paths, "train-demo-r001-y", kind="train", project="demo", status="queued",
                     launcher_pid=os.getpid())
    monkeypatch.setattr(worker, "dispatch", lambda ctx, p, job: (_ for _ in ()).throw(RuntimeError("x")))
    assert worker.main([str(path)]) == 1
    assert read_json(path)["error"]["code"] == "CRASH"
    assert Project.load(paths.project("demo")).state == "data_built"


def test_worker_keyboard_interrupt_writes_final_status(tmp_path, monkeypatch):
    paths = _paths(tmp_path)
    path = _fake_job(paths, "selftest-ki", kind="selftest", status="queued", launcher_pid=os.getpid())

    def ki(ctx, p, job):
        raise KeyboardInterrupt

    monkeypatch.setattr(worker, "dispatch", ki)
    assert worker.main([str(path)]) == 1
    rec = read_json(path)
    assert rec["status"] == "cancelled" and rec["error"]["code"] == "INTERRUPTED"


def test_worker_bad_usage():
    assert worker.main([]) == 2
    assert worker.main(["does-not-exist.json"]) == 2


# ---- real detached spawns ----------------------------------------------------------------------------
def test_selftest_job_runs_detached_to_done(tmp_path):
    paths = _paths(tmp_path)
    job = jobs.start_job(paths, "selftest", args={"seconds": 1.5, "steps": 3}, python=sys.executable)
    assert job["status"] == "queued" and job["launcher_pid"] and Path(job["log"]).name.endswith(".log")
    st = jobs.wait_job(paths, job["id"], timeout_s=WAIT, poll=0.2)
    assert st["status"] == "done", jobs.tail_log(paths, job["id"])
    assert st["timed_out"] is False
    assert st["result"] == {"slept_s": 1.5, "steps": 3}
    assert st["progress"] == {"step": 3, "total": 3, "message": "selftest step 3/3"}
    assert st["pid"] and st["started"] and st["ended"] and st["heartbeat"] and st["error"] is None
    assert not jobs.pid_alive(st["pid"]) or _wait_until(lambda: not jobs.pid_alive(st["pid"]), 10)
    log = jobs.tail_log(paths, job["id"], 100)
    assert "selftest step 3/3" in log and f"job {job['id']} done" in log
    assert [j["id"] for j in jobs.list_jobs(paths)] == [job["id"]]


def test_selftest_failure_and_crash_paths(tmp_path):
    paths = _paths(tmp_path)
    fail = jobs.start_job(paths, "selftest", args={"seconds": 0.4, "steps": 2, "fail": True},
                          python=sys.executable)
    crash = jobs.start_job(paths, "selftest", args={"seconds": 0.4, "steps": 2, "crash": True},
                           python=sys.executable)
    assert fail["id"] != crash["id"]  # unique even when started within the same second
    st = jobs.wait_job(paths, fail["id"], timeout_s=WAIT, poll=0.2)
    assert st["status"] == "failed" and st["error"]["code"] == "SELFTEST_FAIL"
    assert st["error"]["hint"] and st["error"]["retryable"] is True
    st = jobs.wait_job(paths, crash["id"], timeout_s=WAIT, poll=0.2)
    assert st["status"] == "failed" and st["error"]["code"] == "CRASH"
    assert "RuntimeError: selftest crashed on purpose" in st["error"]["message"]
    log = jobs.tail_log(paths, crash["id"], 200)
    assert "Traceback" in log and "RuntimeError" in log


def test_wait_timeout_then_cancel_kills_the_tree(tmp_path):
    paths = _paths(tmp_path)
    job = jobs.start_job(paths, "selftest", args={"seconds": 120, "steps": 120}, python=sys.executable)
    st = jobs.wait_job(paths, job["id"], timeout_s=1, poll=0.2)
    assert st["timed_out"] is True and st["status"] in ("queued", "running")
    assert _wait_until(lambda: jobs.job_status(paths, job["id"])["status"] == "running")
    pid = jobs.job_status(paths, job["id"])["pid"]
    assert jobs.pid_alive(pid)
    st = jobs.cancel_job(paths, job["id"])
    assert st["status"] == "cancelled" and st["cancelled_now"] is True
    assert st["error"]["code"] == "CANCELLED"
    assert not jobs.pid_alive(pid)
    time.sleep(1.5)  # nothing may overwrite the final status after the kill
    assert jobs.job_status(paths, job["id"])["status"] == "cancelled"
    again = jobs.cancel_job(paths, job["id"])  # idempotent
    assert again["status"] == "cancelled" and again["cancelled_now"] is False


def test_cancel_releases_project_state(tmp_path):
    paths = _paths(tmp_path)
    jid = "train-demo-r001-z"
    _make_project(paths, "demo", "training", jid, "data_built")
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    try:
        _fake_job(paths, jid, kind="train", project="demo", pid=sleeper.pid, launcher_pid=sleeper.pid)
        st = jobs.cancel_job(paths, jid)
        assert st["status"] == "cancelled"
        assert sleeper.wait(timeout=20) is not None
        proj = Project.load(paths.project("demo"))
        assert proj.state == "data_built" and proj.active_job is None
    finally:
        if sleeper.poll() is None:
            sleeper.kill()


def test_stale_detection_with_dead_pid(tmp_path):
    paths = _paths(tmp_path)
    dead = _dead_pid()
    _fake_job(paths, "train-old", pid=dead, launcher_pid=dead, heartbeat=_old_iso(1000))
    st = jobs.job_status(paths, "train-old")
    assert st["status"] == "stale" and st["stale"] and st["alive"] is False
    _fake_job(paths, "train-alive", pid=os.getpid(), pid_token=jobs.process_token(os.getpid()),
              heartbeat=_old_iso(1000))
    assert jobs.job_status(paths, "train-alive")["status"] == "running"  # verified alive: never stale
    _fake_job(paths, "train-queued-dead", status="queued", launcher_pid=dead, heartbeat=None)
    assert jobs.job_status(paths, "train-queued-dead")["status"] == "stale"
    # wait_job returns at once on a stale job
    st = jobs.wait_job(paths, "train-old", timeout_s=30, poll=0.1)
    assert st["status"] == "stale" and st["waited_s"] < 5


def test_busy_refusal_and_stale_jobs_do_not_block(tmp_path):
    paths = _paths(tmp_path)
    _fake_job(paths, "train-live", pid=os.getpid(), heartbeat=now_iso())
    with pytest.raises(FtmError) as e:
        jobs.start_job(paths, "export", "demo", 1, {})
    assert e.value.code == "BUSY" and e.value.retryable
    assert "ftm job wait train-live" in e.value.next_actions
    # a non-heavy selftest may still run alongside
    st = jobs.start_job(paths, "selftest", args={"seconds": 0.2, "steps": 1}, python=sys.executable)
    assert jobs.wait_job(paths, st["id"], timeout_s=WAIT, poll=0.2)["status"] == "done"
    # once the heavy job is stale, the GPU is free again
    _fake_job(paths, "train-live", pid=_dead_pid(), launcher_pid=None, heartbeat=_old_iso(1000))
    jobs.assert_idle(paths)


def test_child_survives_parent_exit(tmp_path):
    paths = _paths(tmp_path)
    code = textwrap.dedent(f"""
        import json, sys
        from pathlib import Path
        from ftm import jobs
        from ftm.paths import Paths
        job = jobs.start_job(Paths(Path({str(paths.home)!r})), "selftest",
                             args={{"seconds": 4, "steps": 4}}, python=sys.executable)
        print(json.dumps(job))
    """)
    env = dict(os.environ, PYTHONPATH=str(ENGINE_SRC))
    parent = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env,
                            timeout=60, check=False)
    assert parent.returncode == 0, parent.stderr
    job = json.loads(parent.stdout.strip().splitlines()[-1])
    # the parent is gone; the job must still be alive and finish on its own
    st = jobs.job_status(paths, job["id"])
    assert st["status"] in ("queued", "running"), st
    st = jobs.wait_job(paths, job["id"], timeout_s=WAIT, poll=0.2)
    assert st["status"] == "done", jobs.tail_log(paths, job["id"])


def test_tail_log(tmp_path):
    paths = _paths(tmp_path)
    jobs.log_path(paths, "x-1").write_text("\n".join(f"line {i}" for i in range(100)) + "\n", encoding="utf-8")
    assert jobs.tail_log(paths, "x-1", 3) == "line 97\nline 98\nline 99"
    assert jobs.tail_log(paths, "missing-1") == ""


def test_list_jobs_filters_by_project(tmp_path):
    paths = _paths(tmp_path)
    _fake_job(paths, "a-1", project="p1", status="done", created="2026-01-01T00:00:00Z")
    _fake_job(paths, "b-1", project="p2", status="done", created="2026-01-02T00:00:00Z")
    (paths.jobs / "junk.json").write_text("{not json", encoding="utf-8")
    assert [j["id"] for j in jobs.list_jobs(paths)] == ["b-1", "a-1"]
    assert [j["id"] for j in jobs.list_jobs(paths, "p1")] == ["a-1"]


def test_light_env_imports_stay_light():
    out = subprocess.run([sys.executable, "-c",
                          ("import sys, ftm.jobs, ftm.worker; "
                           "print(sorted(m for m in ('torch', 'transformers', 'peft') if m in sys.modules))")],
                         capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=str(ENGINE_SRC)),
                         timeout=60, check=False)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "[]"


# ---- review fixes: pid reuse, smoke runs, cancelled-before-start -------------------------------------
def test_process_token_identifies_the_process():
    tok = jobs.process_token(os.getpid())
    assert tok and tok == jobs.process_token(os.getpid())
    assert jobs.process_token(None) is None
    # an exited process may still be readable while a handle is open; liveness checks the exit code first
    assert jobs.proc_alive(_dead_pid(), tok) is False
    assert jobs.proc_alive(os.getpid(), tok) is True and jobs.proc_alive(os.getpid(), "other") is False


def test_recycled_pid_is_neither_alive_nor_killed(tmp_path):
    """After a reboot / pid reuse the record's pid belongs to an unrelated process: never kill it."""
    paths = _paths(tmp_path)
    jid = "train-demo-r001-reuse"
    _make_project(paths, "demo", "training", jid, "data_built")
    bystander = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    try:
        _fake_job(paths, jid, kind="train", project="demo", pid=bystander.pid, pid_token="not-this-process",
                  launcher_pid=bystander.pid, launcher_token="not-this-process", heartbeat=_old_iso(1000))
        st = jobs.job_status(paths, jid)
        assert st["alive"] is False and st["status"] == "stale"
        st = jobs.cancel_job(paths, jid)
        assert st["status"] == "cancelled" and st["killed_pids"] == []
        time.sleep(0.5)
        assert bystander.poll() is None  # the unrelated process survived
        assert Project.load(paths.project("demo")).state == "data_built"
        # the matching token is the same process: alive
        _fake_job(paths, "train-x-2", pid=bystander.pid, pid_token=jobs.process_token(bystander.pid))
        assert jobs.job_status(paths, "train-x-2")["alive"] is True
    finally:
        bystander.kill()
        bystander.wait(timeout=20)


def test_worker_records_its_process_token(tmp_path, monkeypatch):
    paths = _paths(tmp_path)
    path = _fake_job(paths, "selftest-tok", kind="selftest", status="queued", launcher_pid=os.getpid())
    monkeypatch.setattr(worker, "dispatch", lambda ctx, p, job: {})
    assert worker.main([str(path)]) == 0
    rec = read_json(path)
    assert rec["pid"] == os.getpid() and rec["pid_token"] == jobs.process_token(os.getpid())


def test_smoke_train_does_not_advance_to_trained(tmp_path, monkeypatch):
    paths = _paths(tmp_path)
    jid = "train-demo-r001-smoke"
    _make_project(paths, "demo", "training", jid, "data_built")
    path = _fake_job(paths, jid, kind="train", project="demo", status="queued", launcher_pid=os.getpid(),
                     args={"smoke": True})
    monkeypatch.setattr(worker, "dispatch", lambda ctx, p, job: {"steps": 2})
    assert worker.main([str(path)]) == 0
    assert read_json(path)["status"] == "done"
    proj = Project.load(paths.project("demo"))
    assert proj.state == "data_built" and proj.active_job is None and proj.pre_job_state is None
    assert "smoke" in proj.history[-1]["event"]


def test_worker_does_not_resurrect_a_cancelled_job(tmp_path, monkeypatch):
    paths = _paths(tmp_path)
    path = _fake_job(paths, "selftest-cx", kind="selftest", status="cancelled", launcher_pid=None)
    monkeypatch.setattr(worker, "dispatch", lambda ctx, p, job: pytest.fail("must not run"))
    assert worker.main([str(path)]) == 1
    assert read_json(path)["status"] == "cancelled"


# ---- review fixes: unverifiable liveness, macOS token, last_job from the worker ---------------------------
def test_compute_stale_for_an_unverifiable_process():
    limit = jobs.UNVERIFIED_STALE_FACTOR * defaults.STALE_SECONDS
    running = {"status": "running", "pid": 123, "heartbeat": _old_iso(defaults.STALE_SECONDS + 60)}
    assert jobs.compute_stale(running, alive=None) is False  # might still be ours: give it time
    assert jobs.compute_stale({**running, "heartbeat": _old_iso(limit + 60)}, alive=None) is True
    assert jobs.compute_stale({**running, "heartbeat": _old_iso(limit + 60)}, alive=True) is False
    queued = {"status": "queued", "launcher_pid": 5, "created": _old_iso(limit + 60)}
    assert jobs.compute_stale(queued, alive=None) is True
    assert jobs.compute_stale({**queued, "created": now_iso()}, alive=None) is False


def test_unreadable_token_goes_stale_and_is_never_killed(tmp_path, monkeypatch):
    """Windows ACCESS_DENIED / unreadable token: alive-looking pid, but the job goes stale and is not killed."""
    paths = _paths(tmp_path)
    jid = "train-demo-r001-denied"
    _make_project(paths, "demo", "training", jid, "data_built")
    bystander = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    try:
        monkeypatch.setattr(jobs, "process_token", lambda pid: None)  # e.g. a SYSTEM process
        assert jobs.proc_liveness(bystander.pid, "tok") is None and jobs.proc_alive(bystander.pid, "tok")
        _fake_job(paths, jid, kind="train", project="demo", pid=bystander.pid, pid_token="tok",
                  launcher_pid=None, heartbeat=now_iso())
        st = jobs.job_status(paths, jid)
        assert st["status"] == "running" and st["alive"] is True and st["alive_unverified"] is True
        _fake_job(paths, jid, kind="train", project="demo", pid=bystander.pid, pid_token="tok",
                  launcher_pid=None, heartbeat=_old_iso(jobs.UNVERIFIED_STALE_FACTOR * defaults.STALE_SECONDS + 60))
        st = jobs.job_status(paths, jid)
        assert st["status"] == "stale" and st["error"]["code"] == "STALE"
        jobs.assert_idle(paths)  # a stale job no longer blocks the GPU
        st = jobs.cancel_job(paths, jid)
        assert st["status"] == "cancelled" and st["killed_pids"] == []
        time.sleep(0.5)
        assert bystander.poll() is None
        proj = Project.load(paths.project("demo"))
        assert proj.state == "data_built" and proj.last_job["code"] == "CANCELLED"
    finally:
        bystander.kill()
        bystander.wait(timeout=20)


def test_macos_process_token_uses_ps(monkeypatch):
    calls = []

    def fake_run(argv, **kw):
        calls.append(argv)
        ok = argv[-1] == "4321"
        return subprocess.CompletedProcess(argv, 0 if ok else 1, stdout="Thu Dec 18 10:00:00 2026\n" if ok else "")

    monkeypatch.setattr(jobs.sys, "platform", "darwin")
    monkeypatch.setattr(jobs.subprocess, "run", fake_run)
    assert jobs.process_token(4321) == "Thu Dec 18 10:00:00 2026"
    assert calls[-1] == ["ps", "-o", "lstart=", "-p", "4321"]
    assert jobs.process_token(999) is None


def test_worker_failure_is_recorded_as_last_job(tmp_path, monkeypatch):
    paths = _paths(tmp_path)
    jid = "train-demo-r001-lj"
    _make_project(paths, "demo", "training", jid, "data_built")
    path = _fake_job(paths, jid, kind="train", project="demo", status="queued", launcher_pid=os.getpid())

    def boom(ctx, p, job):
        raise FtmError("LOW_VRAM", "not enough VRAM", hint="close other GPU apps", retryable=True)

    monkeypatch.setattr(worker, "dispatch", boom)
    assert worker.main([str(path)]) == 1
    proj = Project.load(paths.project("demo"))
    assert proj.state == "data_built" and proj.active_job is None
    lj = proj.last_job
    assert lj["id"] == jid and lj["kind"] == "train" and lj["round"] == 1 and lj["code"] == "LOW_VRAM"
    assert lj["message"] == "not enough VRAM" and lj["hint"] == "close other GPU apps" and lj["ts"]
    assert proj.failure_streak == {"kind": "train", "round": 1, "code": "LOW_VRAM", "count": 1}
