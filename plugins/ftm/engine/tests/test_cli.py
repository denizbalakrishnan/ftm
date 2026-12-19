"""CLI state machine: drives `ftm.cli.main` end to end with only the detached job launch faked."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from ftm import cli, jobs
from ftm.paths import Paths
from ftm.project import Project
from ftm.util import now_iso, read_json, read_jsonl, write_json

EXAMPLE_SPEC = Path(__file__).resolve().parents[2] / "examples" / "notes2json" / "spec.yaml"
NAMES = ["Ana", "Ben", "Chen", "Dee", "Eli", "Fay", "Gus", "Hal", "Ivy", "Jo"]
TASKS = ["send the invoice", "update the roadmap", "book the venue", "fix the login bug", "draft the memo",
         "call the vendor", "review the budget", "ship the beta", "clean the backlog", "write release notes"]
DUES = ["Friday", "Monday", None, "2026-03-04", "next week"]


def _row(i: int) -> dict:
    a, b = NAMES[i % 10], NAMES[(i * 3 + 1) % 10]
    t1, t2 = TASKS[i % 10], TASKS[(i * 7 + 3) % 10]
    due = DUES[i % 5]
    notes = (f"standup #{i}: {a} will {t1}" + (f" by {due}" if due else "") +
             f". {b} said they'd {t2} (urgent!). misc chatter about lunch, item {i * 17 % 101}.")
    items = [{"task": t1, "owner": a, "due": due, "priority": "medium"},
             {"task": t2, "owner": b, "due": None, "priority": "high"}]
    return {"messages": [{"role": "user", "content": notes},
                         {"role": "assistant", "content": json.dumps({"items": items})}]}


def _write_rows(path: Path, rows: range) -> Path:
    path.write_text("\n".join(json.dumps(_row(i)) for i in rows) + "\n", encoding="utf-8")
    return path


def run(capsys, *argv: str) -> dict:
    code = cli.main(list(argv))
    out = capsys.readouterr().out
    assert code == 0, out
    return json.loads(out)


@pytest.fixture()
def home(tmp_path, monkeypatch):
    h = tmp_path / "home"
    h.mkdir()
    monkeypatch.setenv("FTM_HOME", str(h))
    monkeypatch.setattr("ftm.paths.CONFIG_FILE", tmp_path / "cfg" / "config.json")
    return h


@pytest.fixture()
def fake_launch(home, monkeypatch):
    """Record start_job calls instead of spawning a worker; pretend the train venv exists."""
    calls: list[dict] = []
    py = Paths(home).train_python
    py.parent.mkdir(parents=True, exist_ok=True)
    py.write_text("", encoding="utf-8")

    def start_job(paths, kind, project=None, round=None, args=None, python=None, job_id=None):
        job = {"id": job_id, "kind": kind, "project": project, "round": round, "args": args or {},
               "status": "queued", "log": ""}
        jobs.save_job_file(jobs.job_path(paths, job_id), job)
        calls.append(job)
        return job

    monkeypatch.setattr(jobs, "start_job", start_job)
    monkeypatch.setattr(jobs, "job_alive", lambda job: False)
    monkeypatch.setattr(jobs, "job_liveness", lambda job: False)
    return calls


def _finish(home: Path, job: dict, ok: bool = True, error: dict | None = None) -> str | None:
    """What the worker does at the end of a job."""
    job = {**job, "status": "done" if ok else "failed", "error": error}
    jobs.save_job_file(jobs.job_path(Paths(home), job["id"]), job)
    return jobs.release_project(Paths(home), job, ok, job["id"])


def _project(home: Path, name: str = "notes2json") -> Project:
    return Project.load(Paths(home).project(name))


def test_init_data_golden_baseline(home, fake_launch, capsys, tmp_path):
    env = run(capsys, "init", "--spec", str(EXAMPLE_SPEC))
    assert env["status"] == "ok" and _project(home).state == "spec"

    env = run(capsys, "data", "add", str(_write_rows(tmp_path / "real.jsonl", range(0, 30))), "--source", "real")
    assert env["data"]["added"] == 30, env
    env = run(capsys, "data", "add", str(_write_rows(tmp_path / "syn.jsonl", range(30, 110))),
              "--source", "synthetic")
    assert env["data"]["added"] == 80, env

    env = run(capsys, "next")
    assert any("freeze-golden" in a for a in env["next_actions"])
    env = run(capsys, "data", "freeze-golden", "--size", "12")
    assert env["status"] == "ok", env
    assert _project(home).state == "golden_frozen"

    env = run(capsys, "data", "freeze-golden")  # frozen stays frozen
    assert env["status"] == "error" and env["error"]["code"] == "FROZEN"

    env = run(capsys, "baseline")
    assert env["status"] == "running", env
    job = fake_launch[-1]
    assert job["kind"] == "export" and job["round"] == 0 and job["args"] == {"base_only": True}
    proj = _project(home)
    # the job id is on the project before the worker could have run: release must find it
    assert proj.state == "exporting" and proj.active_job == job["id"]
    assert _finish(home, job) == "exported"

    env = run(capsys, "next")
    assert any(a.startswith("ftm eval") for a in env["next_actions"]), env


def test_wrong_state_is_an_error_envelope(home, fake_launch, capsys):
    run(capsys, "init", "--spec", str(EXAMPLE_SPEC))
    env = run(capsys, "train")
    assert env["status"] == "error" and env["error"]["code"] == "WRONG_STATE"
    assert fake_launch == []


def test_failed_job_restores_previous_state(home, fake_launch, capsys):
    run(capsys, "init", "--spec", str(EXAMPLE_SPEC))
    proj = _project(home)
    proj.set_state("exported", "test")
    proj.save(Paths(home).project(proj.name))
    run(capsys, "eval")
    assert _finish(home, fake_launch[-1], ok=False) == "exported"


def test_next_recovers_a_job_that_finished_unrecorded(home, fake_launch, capsys):
    run(capsys, "init", "--spec", str(EXAMPLE_SPEC))
    pp = Paths(home).project("notes2json")
    proj = _project(home)
    proj.set_state("data_built", "test")
    proj.save(pp)
    run(capsys, "train", "--smoke")
    job = {**fake_launch[-1], "status": "done"}
    jobs.save_job_file(jobs.job_path(Paths(home), job["id"]), job)  # worker died before releasing
    run(capsys, "next")
    # a smoke run is a pipeline check: it must not advance to `trained`
    assert _project(home).state == "data_built"


def test_plan_requires_hypothesis_and_validates_changes(home, capsys, monkeypatch):
    run(capsys, "init", "--spec", str(EXAMPLE_SPEC))
    pp = Paths(home).project("notes2json")
    proj = _project(home)
    proj.set_state("decided", "test")
    proj.save(pp)
    monkeypatch.setattr("ftm.hardware.detect", lambda home: {"accelerator": "cpu"})
    env = run(capsys, "plan", "--hypothesis", "short")
    assert env["error"]["code"] == "NO_HYPOTHESIS"
    env = run(capsys, "plan", "--hypothesis", "more epochs fixes underfitting", "--change", "not_a_key=1")
    assert env["status"] == "error", env
    env = run(capsys, "plan", "--hypothesis", "more epochs fixes underfitting", "--change", "epochs=3")
    assert env["status"] == "ok", env
    assert env["data"]["changes"] == {"epochs": 3}
    assert _project(home).state == "round_planned" and _project(home).round == 1


def test_data_build_applies_real_repeat_from_plan_and_carried_overrides(home, capsys, monkeypatch, tmp_path):
    run(capsys, "init", "--spec", str(EXAMPLE_SPEC))
    run(capsys, "data", "add", str(_write_rows(tmp_path / "real.jsonl", range(30))), "--source", "real")
    run(capsys, "data", "add", str(_write_rows(tmp_path / "syn.jsonl", range(30, 110))), "--source", "synthetic")
    run(capsys, "data", "freeze-golden", "--size", "12")
    pp = Paths(home).project("notes2json")
    _set(home, state="decided")
    monkeypatch.setattr("ftm.hardware.detect", lambda home: {"accelerator": "cpu"})
    monkeypatch.setattr("ftm.defaults.MIN_TRAIN_ROWS", 10)  # the template rows leave a small pool
    env = run(capsys, "plan", "--hypothesis", "upweighting the real rows fixes their labels", "--change",
              "real_repeat=3")
    assert env["status"] == "ok" and env["data"]["changes"] == {"real_repeat": 3}, env
    env = run(capsys, "data", "build")
    assert env["status"] == "ok", env
    m = env["data"]
    n_real = sum(1 for r in read_jsonl(pp.round_dir(1) / "train.jsonl")
                 if r["source"] == "real" and "#rep" not in r["id"])
    assert m["real_repeat"] == 3 and m["counts_by_source"]["real"] == 3 * n_real
    assert m["rows"] == m["unique_rows"] + 2 * n_real
    # a champion's carried override applies when the round's plan does not set it
    _set(home, state="decided", overrides={"real_repeat": 2})
    run(capsys, "plan", "--hypothesis", "a second round on top of the upweighted champion")
    env = run(capsys, "data", "build")
    assert env["data"]["real_repeat"] == 2, env
    # the minimum counts distinct examples: copies that lift `rows` over it do not pass the gate
    monkeypatch.setattr("ftm.defaults.MIN_TRAIN_ROWS", env["data"]["unique_rows"] + 1)
    _set(home, state="round_planned")
    env = run(capsys, "data", "build")
    assert env["status"] == "needs_action" and env["data"]["rows"] >= env["data"]["unique_rows"] + 1, env


def test_parse_changes_casts():
    assert cli._parse_changes(["a=1", "b=0.5", "c=true", "d=x"]) == {"a": 1, "b": 0.5, "c": True, "d": "x"}
    with pytest.raises(Exception):
        cli._parse_changes(["novalue"])


# ---- review fixes: re-plan, last job error, repeated-failure pause, re-export, init --force, prune -------
def _set(home: Path, **fields) -> Project:
    pp = Paths(home).project("notes2json")
    proj = _project(home)
    for k, v in fields.items():
        setattr(proj, k, v)
    proj.save(pp)
    return proj


def _running_job(home: Path, jid: str = "train-notes2json-r001-live") -> None:
    """A heavy job record whose process is verifiably alive (this test process)."""
    jobs.save_job_file(jobs.job_path(Paths(home), jid), {
        "id": jid, "kind": "train", "project": "notes2json", "round": 1, "args": {}, "status": "running",
        "pid": os.getpid(), "pid_token": jobs.process_token(os.getpid()), "created": now_iso(),
        "started": now_iso(), "heartbeat": now_iso(), "progress": {}, "error": None, "log": ""})


OOM = {"code": "OOM", "message": "out of memory", "hint": "lower seq_len", "retryable": True}


def test_plan_replans_the_current_round_in_data_built(home, capsys, monkeypatch):
    run(capsys, "init", "--spec", str(EXAMPLE_SPEC))
    pp = Paths(home).project("notes2json")
    pp.round_dir(1).mkdir(parents=True, exist_ok=True)
    write_json(pp.round_dir(1) / "plan.json", {"round": 1, "hypothesis": "bf16 trains faster here",
                                               "changes": {"precision": "bf16"}, "created": now_iso()})
    (pp.round_dir(1) / "train.jsonl").write_text("{}\n", encoding="utf-8")
    _set(home, state="data_built", round=1)
    # a hardware-dependent change is checked against this machine when planning
    monkeypatch.setattr("ftm.hardware.detect", lambda home: {"accelerator": "cuda", "compute_capability": "7.5"})
    env = run(capsys, "plan", "--hypothesis", "bf16 should be fine on this gpu", "--change", "precision=bf16")
    assert env["error"]["code"] == "BAD_OVERRIDE", env
    env = run(capsys, "plan", "--round", "2", "--hypothesis", "fp16 with more epochs helps", "--change", "epochs=2")
    assert env["error"]["code"] == "WRONG_ROUND", env
    env = run(capsys, "plan", "--hypothesis", "fp16 with more epochs helps", "--change", "precision=fp16")
    assert env["status"] == "ok" and env["summary"].startswith("Re-planned round 1"), env
    proj = _project(home)
    assert proj.state == "round_planned" and proj.round == 1
    plan = read_json(pp.round_dir(1) / "plan.json")
    assert plan["changes"] == {"precision": "fp16"} and plan["replaces"]["changes"] == {"precision": "bf16"}
    assert (pp.round_dir(1) / "train.jsonl").exists()  # the round's data is kept
    led = read_jsonl(pp.ledger)
    assert led[-1]["event"] == "replan" and led[-1]["replanned_round"] == 1 and "round" not in led[-1]
    assert "re-planned" in proj.history[-1]["event"]
    env = run(capsys, "plan", "--hypothesis", "fp16 with more epochs helps a lot", "--change", "epochs=3")
    assert env["status"] == "ok" and _project(home).round == 1  # round_planned can re-plan too


def test_next_reports_a_failed_job_until_a_new_job_starts(home, fake_launch, capsys):
    run(capsys, "init", "--spec", str(EXAMPLE_SPEC))
    _set(home, state="data_built", round=1)
    run(capsys, "train")
    err = {"code": "BAD_OVERRIDE", "message": "precision=bf16 needs cc 8.0", "hint": "Use fp16", "retryable": False}
    assert _finish(home, fake_launch[-1], ok=False, error=err) == "data_built"
    env = run(capsys, "next")  # a cold session: the worker already released the project
    assert env["status"] == "needs_action", env
    lje = env["data"]["last_job_error"]
    assert lje["code"] == "BAD_OVERRIDE" and lje["kind"] == "train" and lje["id"] == fake_launch[-1]["id"]
    assert lje["error"]["hint"] == "Use fp16" and lje["status"] == "failed"
    assert "BAD_OVERRIDE" in env["summary"]
    assert env["next_actions"][0].startswith("ftm train")
    assert any("re-plan" in a and "ftm plan" in a for a in env["next_actions"])
    run(capsys, "train")
    assert _project(home).last_job is None
    _finish(home, fake_launch[-1], ok=True)
    env = run(capsys, "next")
    assert env["status"] == "ok" and "last_job_error" not in env["data"]


def test_repeated_failures_pause_and_resume_returns_to_the_failed_state(home, fake_launch, capsys):
    run(capsys, "init", "--spec", str(EXAMPLE_SPEC))
    _set(home, state="data_built", round=1)
    for i in range(3):
        run(capsys, "train")
        _finish(home, fake_launch[-1], ok=False, error=OOM)
        assert _project(home).state == ("paused" if i == 2 else "data_built")
    proj = _project(home)
    assert proj.pause_reason == "repeated failure: OOM" and proj.resume_state == "data_built"
    env = run(capsys, "next")
    assert env["status"] == "needs_action" and env["data"]["resume_state"] == "data_built"
    assert env["data"]["last_job_error"]["code"] == "OOM" and "paused" in env["summary"]
    assert any(a.startswith("ftm resume") for a in env["next_actions"])
    env = run(capsys, "resume")
    proj = _project(home)
    assert proj.state == "data_built" and proj.pause_reason is None and proj.failure_streak == {}
    run(capsys, "train")
    _finish(home, fake_launch[-1], ok=False, error=OOM)
    assert _project(home).state == "data_built"  # the count restarted after resume


def test_failure_streak_counts_one_kind_in_one_round_and_ignores_cancels():
    p = Project(name="demo", state="data_built", round=1)
    for _ in range(5):
        p.begin_job("train", "j")
        p.end_job("train", ok=False, error={"code": "CANCELLED"})
    assert p.state == "data_built" and p.last_job["code"] == "CANCELLED" and p.failure_streak == {}
    for _ in range(2):
        p.begin_job("train", "j")
        p.end_job("train", ok=False, error=OOM)
    p.round = 2  # another round starts a new streak
    p.begin_job("train", "j")
    p.end_job("train", ok=False, error=OOM)
    assert p.state == "data_built" and p.failure_streak["count"] == 1
    p.begin_job("train", "j")
    p.end_job("train", ok=True)
    assert p.failure_streak == {} and p.last_job is None


def test_reexport_is_offered_and_rebuilds_the_evaluated_quant(home, fake_launch, capsys):
    run(capsys, "init", "--spec", str(EXAMPLE_SPEC))
    pp = Paths(home).project("notes2json")
    _set(home, state="rated", round=1)
    env = run(capsys, "next")
    assert env["next_actions"][0].startswith("ftm decide")
    assert any("MODEL_MISSING" in a and a.endswith("ftm export --reexport --project notes2json")
               for a in env["next_actions"][1:])
    env = run(capsys, "export", "--reexport")  # no export.json: cannot know which quant was measured
    assert env["error"]["code"] == "NO_EXPORT_RECORD" and fake_launch == []
    pp.round_dir(1).mkdir(parents=True, exist_ok=True)
    write_json(pp.round_dir(1) / "export.json", {"chosen_quant": "Q8_0"})
    env = run(capsys, "export", "--reexport")
    assert env["status"] == "running", env
    assert fake_launch[-1]["args"] == {"base_only": False, "reexport": True, "quants": ["Q8_0"]}
    assert _finish(home, fake_launch[-1]) == "rated"  # results kept
    # eval failed because the model vanished: the re-export becomes the first action
    _set(home, state="exported", last_job={"id": "eval-x", "kind": "eval", "round": 1, "code": "MODEL_MISSING",
                                          "message": "gone", "hint": "", "ts": now_iso()})
    env = run(capsys, "next")
    assert env["next_actions"][0] == "ftm export --reexport --project notes2json", env
    assert sum("--reexport" in a for a in env["next_actions"]) == 1


def test_init_force_archives_the_old_project_and_refuses_while_a_job_runs(home, capsys):
    run(capsys, "init", "--spec", str(EXAMPLE_SPEC))
    paths = Paths(home)
    pp = paths.project("notes2json")
    (pp.round_dir(1)).mkdir(parents=True, exist_ok=True)
    write_json(pp.round_dir(1) / "veto.json", {"veto": True})
    _set(home, state="rated", round=1)
    env = run(capsys, "init", "--spec", str(EXAMPLE_SPEC))
    assert env["error"]["code"] == "EXISTS"
    _running_job(home)
    env = run(capsys, "init", "--spec", str(pp.spec), "--force")
    assert env["error"]["code"] == "BUSY" and env["error"]["retryable"], env
    assert _project(home).state == "rated"  # untouched
    jobs.save_job_file(jobs.job_path(paths, "train-notes2json-r001-live"),
                       {**jobs.load_job_file(jobs.job_path(paths, "train-notes2json-r001-live")), "status": "done"})
    env = run(capsys, "init", "--spec", str(pp.spec), "--force")  # the spec inside the old folder works
    assert env["status"] == "ok", env
    archived = Path(env["data"]["archived_to"])
    assert archived.parent == paths.projects and archived.name.startswith("notes2json.old-")
    assert (archived / "rounds" / "r001" / "veto.json").exists() and (archived / "project.archived.json").exists()
    assert not pp.round_dir(1).exists() and pp.spec.exists()
    proj = _project(home)
    assert proj.state == "spec" and proj.round == 0
    assert paths.list_projects() == ["notes2json"]
    env = run(capsys, "status")
    assert [p["name"] for p in env["data"]["projects"]] == ["notes2json"]


def test_prune_refuses_while_busy_and_keeps_the_current_round(home, capsys):
    run(capsys, "init", "--spec", str(EXAMPLE_SPEC))
    pp = Paths(home).project("notes2json")
    for r in (0, 1, 2):
        for sub in ("adapter", "export_tmp"):
            (pp.round_dir(r) / sub).mkdir(parents=True, exist_ok=True)
            (pp.round_dir(r) / sub / "f.bin").write_bytes(b"x" * 10)
    _set(home, state="trained", round=2, champion_round=1)
    _running_job(home)
    env = run(capsys, "prune", "--dry-run")
    assert env["error"]["code"] == "BUSY" and env["error"]["retryable"], env
    jobs.job_path(Paths(home), "train-notes2json-r001-live").unlink()
    env = run(capsys, "prune")
    assert env["status"] == "ok", env
    assert not (pp.round_dir(0) / "adapter").exists() and not (pp.round_dir(0) / "export_tmp").exists()
    assert (pp.round_dir(1) / "adapter").exists() and not (pp.round_dir(1) / "export_tmp").exists()
    assert (pp.round_dir(2) / "adapter").exists() and (pp.round_dir(2) / "export_tmp").exists()


def test_start_rollback_never_clobbers_a_concurrent_claim(home, fake_launch, capsys, monkeypatch):
    from ftm.util import FtmError
    run(capsys, "init", "--spec", str(EXAMPLE_SPEC))
    pp = Paths(home).project("notes2json")
    prev = {"id": "train-old", "kind": "train", "round": 1, "code": "OOM", "message": "", "hint": "", "ts": now_iso()}
    _set(home, state="data_built", round=1, last_job=prev)

    def busy_after_other_claim(paths, kind, project=None, round=None, args=None, python=None, job_id=None):
        other = Project.load(pp)
        other.active_job = "train-other"  # another command claimed the project meanwhile
        other.save(pp)
        raise FtmError("BUSY", "another job", retryable=True)

    monkeypatch.setattr(jobs, "start_job", busy_after_other_claim)
    env = run(capsys, "train")
    assert env["error"]["code"] == "BUSY"
    assert _project(home).active_job == "train-other" and _project(home).state == "training"

    _set(home, state="data_built", active_job=None, pre_job_state=None, last_job=prev)
    monkeypatch.setattr(jobs, "start_job", lambda *a, **k: (_ for _ in ()).throw(FtmError("SPAWN_FAILED", "x")))
    env = run(capsys, "train")
    proj = _project(home)
    assert env["error"]["code"] == "SPAWN_FAILED" and proj.state == "data_built" and proj.active_job is None
    assert proj.last_job == prev and proj.failure_streak == {}  # not counted as a job failure

    # the claim is re-checked against project.json right before it is written
    def other_claims(paths, exclude=None):
        _set(home, active_job="train-other", state="training")

    monkeypatch.setattr(jobs, "assert_idle", other_claims)
    env = run(capsys, "train")
    assert env["error"]["code"] == "BUSY" and _project(home).active_job == "train-other"


def test_next_releases_a_project_whose_job_record_is_missing(home, fake_launch, capsys):
    run(capsys, "init", "--spec", str(EXAMPLE_SPEC))
    pp = Paths(home).project("notes2json")
    proj = _project(home)
    proj.set_state("data_built", "test")
    proj.save(pp)
    run(capsys, "train")
    jobs.job_path(Paths(home), fake_launch[-1]["id"]).unlink()  # the record vanished
    env = run(capsys, "next")
    assert _project(home).state == "data_built" and _project(home).active_job is None
    assert env["data"]["last_job_error"]["code"] == "NO_JOB"


def test_init_force_unregisters_the_archived_champion(home, capsys):
    from ftm.project import registry_load, registry_update
    run(capsys, "init", "--spec", str(EXAMPLE_SPEC))
    registry_update(Paths(home), "notes2json", latest="ftm-notes2json:latest", champion_round=1)
    env = run(capsys, "init", "--spec", str(EXAMPLE_SPEC), "--force")
    assert env["data"]["unregistered_model"] == "ftm-notes2json:latest"
    assert "notes2json" not in registry_load(Paths(home))["projects"]


def test_config_set_home_warns_when_ftm_home_wins(home, capsys, tmp_path):
    short = str(Path(tmp_path.anchor) / "ftm-other")  # only stored, never created; long paths are refused
    env = run(capsys, "config", "set", "home", short)
    assert env["status"] == "needs_action" and env["data"]["resolved_home"] == str(home)


# ---- golden extensions ---------------------------------------------------------------------
EXT_NOTES = ["Facilities sync: Rosa orders ergonomic chairs for the third floor once procurement approves.",
             "Hiring huddle: Malik schedules panel interviews for the data engineer role before payroll closes.",
             "Board prep: Ines polishes the revenue slide while Tomas checks churn numbers with finance."]


def _ext_file(path: Path) -> Path:
    rows = [{"id": f"ext-{i}", "source": "real",
             "messages": [{"role": "user", "content": t},
                          {"role": "assistant", "content": json.dumps(
                              {"items": [{"task": "follow up", "owner": None, "due": None, "priority": "low"}]})}]}
            for i, t in enumerate(EXT_NOTES)]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def _frozen_project(capsys, tmp_path):
    run(capsys, "init", "--spec", str(EXAMPLE_SPEC))
    run(capsys, "data", "add", str(_write_rows(tmp_path / "real.jsonl", range(30))), "--source", "real")
    run(capsys, "data", "freeze-golden", "--size", "12")


def test_data_extend_golden_command(home, fake_launch, capsys, tmp_path):
    _frozen_project(capsys, tmp_path)
    pp = Paths(home).project("notes2json")
    lock_bytes, core_bytes = pp.golden_lock.read_bytes(), pp.golden.read_bytes()
    src = _ext_file(tmp_path / "ext1.jsonl")
    env = run(capsys, "data", "extend-golden", "--file", str(src), "--tag", "ext1", "--dry-run")
    assert env["status"] == "ok" and env["data"]["count"] == 3 and env["data"]["dry_run"], env
    assert not pp.golden_ext("ext1").exists() and not any(
        e.get("event") == "golden_extended" for e in read_jsonl(pp.ledger))
    _set(home, state="decided", round=1, champion_round=None)
    env = run(capsys, "data", "extend-golden", "--file", str(src), "--tag", "ext1",
              "--provenance", "written blind by the user")
    assert env["status"] == "ok", env
    assert pp.golden_lock.read_bytes() == lock_bytes and pp.golden.read_bytes() == core_bytes
    lock = read_json(pp.golden_ext_lock("ext1"))
    assert lock["provenance"] == "written blind by the user" and lock["count"] == 3
    ev = [e for e in read_jsonl(pp.ledger) if e.get("event") == "golden_extended"]
    assert ev == [{"ts": ev[0]["ts"], "event": "golden_extended", "tag": "ext1", "count": 3, "sha256": lock["sha256"]}]
    assert _project(home).state == "decided"  # the round's state is not touched
    env = run(capsys, "data", "extend-golden", "--file", str(src), "--tag", "ext1")
    assert env["status"] == "error" and env["error"]["code"] == "GOLDEN_EXT_EXISTS"
    env = run(capsys, "data", "extend-golden", "--tag", "ext2")
    assert env["error"]["code"] == "BAD_ARGS"
    _set(home, state="training", active_job="train-x")
    env = run(capsys, "data", "extend-golden", "--file", str(src), "--tag", "ext2")
    assert env["error"]["code"] == "BUSY" and not pp.golden_ext("ext2").exists()


def test_eval_champion_restores_state(home, fake_launch, capsys, tmp_path):
    _frozen_project(capsys, tmp_path)
    pp = Paths(home).project("notes2json")
    _set(home, state="decided", round=2, champion_round=None)
    env = run(capsys, "eval", "--champion")
    assert env["error"]["code"] == "NO_CHAMPION" and fake_launch == []
    _set(home, state="decided", round=2, champion_round=0)
    env = run(capsys, "eval", "--champion")
    assert env["error"]["code"] == "NOT_EXPORTED" and "baseline" in env["error"]["hint"] and fake_launch == []
    write_json(pp.round_dir(0) / "export.json", {"ollama_model": "ftm-notes2json:r000", "chosen_quant": "Q8_0"})
    write_json(pp.round_dir(0) / "eval" / "summary.json", {"n": 12, "round": 0})
    assert not any("eval --champion" in a for a in run(capsys, "next")["next_actions"])
    run(capsys, "data", "extend-golden", "--file", str(_ext_file(tmp_path / "e.jsonl")), "--tag", "ext1")
    env = run(capsys, "next")  # the champion's eval predates the extension
    assert env["data"]["champion_exam_outdated"] and any(a.startswith("the exam changed") and
                                                          "ftm eval --champion" in a for a in env["next_actions"])

    env = run(capsys, "eval", "--champion", "--samples", "2")
    assert env["status"] == "running", env
    job = fake_launch[-1]
    assert job["kind"] == "eval" and job["round"] == 0 and job["args"] == {"samples": 2, "champion_reeval": True}
    assert _project(home).state == "evaluating" and _project(home).round == 2
    assert _finish(home, job) == "decided"  # back where it was, not `evaluated`
    p = _project(home)
    assert p.round == 2 and p.champion_round == 0 and p.active_job is None and p.pre_job_state is None

    # a failed re-eval also returns to the state it started in
    _set(home, state="judged")
    run(capsys, "eval", "--champion")
    assert _finish(home, fake_launch[-1], ok=False, error={"code": "OLLAMA_DOWN", "message": "down"}) == "judged"
    # a worker that died after finishing the job: `ftm next` recovers without advancing the state
    _set(home, state="rated", last_job=None)
    run(capsys, "eval", "--champion")
    job = {**fake_launch[-1], "status": "done"}
    jobs.save_job_file(jobs.job_path(Paths(home), job["id"]), job)
    run(capsys, "next")
    assert _project(home).state == "rated"


def test_eval_champion_waits_for_a_round_evaluated_on_the_old_exam(home, fake_launch, capsys, tmp_path):
    from ftm.data import golden_versions
    _frozen_project(capsys, tmp_path)
    pp = Paths(home).project("notes2json")
    write_json(pp.round_dir(0) / "export.json", {"ollama_model": "ftm-notes2json:r000", "chosen_quant": "Q8_0"})
    write_json(pp.round_dir(0) / "eval" / "summary.json", {"n": 12, "round": 0})  # legacy: core only
    write_json(pp.round_dir(1) / "eval" / "summary.json", {"n": 12, "round": 1, "golden_versions": golden_versions(pp)})
    _set(home, state="evaluated", round=1, champion_round=0)
    env = run(capsys, "data", "extend-golden", "--file", str(_ext_file(tmp_path / "e.jsonl")), "--tag", "ext1")
    assert env["status"] == "ok" and not any("eval --champion" in a for a in env["next_actions"])
    env = run(capsys, "next")
    assert env["data"]["champion_exam_outdated"]
    assert not any(a.startswith("the exam changed") for a in env["next_actions"])
    assert any(a.startswith("after deciding round 1") for a in env["next_actions"])
    for state, resume in (("evaluated", None), ("judged", None), ("rated", None), ("paused", "rated")):
        _set(home, state=state, resume_state=resume)
        env = run(capsys, "eval", "--champion")
        assert env["error"]["code"] == "CANDIDATE_ON_OLD_EXAM" and "ftm decide" in env["error"]["hint"], state
        assert fake_launch == [] and _project(home).state == state
    # a candidate evaluated on the current exam can be compared with a re-evaluated champion
    write_json(pp.round_dir(1) / "eval" / "summary.json", {"n": 15, "round": 1, "golden_versions": golden_versions(pp)})
    _set(home, state="rated", resume_state=None)
    assert any(a.startswith("the exam changed") for a in run(capsys, "next")["next_actions"])
    assert run(capsys, "eval", "--champion")["status"] == "running"
    _finish(home, fake_launch[-1])
    # once the old-exam round is decided, the champion may be re-evaluated
    write_json(pp.round_dir(1) / "eval" / "summary.json", {"n": 12, "round": 1, "golden_versions": {"core": "x"}})
    _set(home, state="decided")
    assert run(capsys, "eval", "--champion")["status"] == "running"


def test_failed_champion_reeval_is_not_a_round_failure(home, fake_launch, capsys, tmp_path):
    _frozen_project(capsys, tmp_path)
    pp = Paths(home).project("notes2json")
    write_json(pp.round_dir(0) / "export.json", {"ollama_model": "ftm-notes2json:r000", "chosen_quant": "Q8_0"})
    down = {"code": "OLLAMA_DOWN", "message": "down"}
    streak = {"kind": "eval", "round": 1, "code": "OLLAMA_DOWN", "count": 3}
    _set(home, state="paused", round=1, champion_round=0, resume_state="exported",
         pause_reason="repeated failure: OLLAMA_DOWN", failure_streak=streak)
    run(capsys, "eval", "--champion")
    assert _finish(home, fake_launch[-1], ok=False, error=down) == "paused"
    p = _project(home)
    assert p.resume_state == "exported" and p.failure_streak == streak and p.pause_reason.endswith("OLLAMA_DOWN")
    assert p.last_job["code"] == "OLLAMA_DOWN" and p.last_job["round"] == 0
    run(capsys, "resume")
    assert _project(home).state == "exported"
    # failures of the champion's re-eval never add up to a pause of the current round
    _set(home, failure_streak={"kind": "eval", "round": 1, "code": "OLLAMA_DOWN", "count": 2})
    for _ in range(3):
        run(capsys, "eval", "--champion")
        assert _finish(home, fake_launch[-1], ok=False, error=down) == "exported"
    assert _project(home).failure_streak["count"] == 2
    # nor does a failed job that `ftm next` recovers
    run(capsys, "eval", "--champion")
    job = {**fake_launch[-1], "status": "failed", "error": {"code": "MODEL_MISSING", "message": "gone"}}
    jobs.save_job_file(jobs.job_path(Paths(home), job["id"]), job)
    env = run(capsys, "next")
    p = _project(home)
    assert p.state == "exported" and p.failure_streak["count"] == 2 and p.last_job["round"] == 0
    # the champion's missing model is not this round's: no re-export of round 1 up front
    assert env["next_actions"][0].startswith("ftm eval") and "export --reexport" not in env["next_actions"][0]
