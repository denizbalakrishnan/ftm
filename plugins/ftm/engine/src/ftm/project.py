"""project.json state, transitions, registry and ledger (ARCHITECTURE §3, §5)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from . import defaults
from .paths import Paths, ProjectPaths
from .util import FtmError, append_jsonl, now_iso, read_json, write_json

STATES = (
    "spec", "golden_frozen", "round_planned", "data_built", "training", "trained",
    "exporting", "exported", "evaluating", "evaluated", "judged", "rated", "decided", "paused",
)
# job kind -> (state while running, state after success)
JOB_STATES = {
    "train": ("training", "trained"),
    "export": ("exporting", "exported"),
    "eval": ("evaluating", "evaluated"),
}
RUNNING_STATES = tuple(running for running, _ in JOB_STATES.values())
REPEATED_FAILURE_LIMIT = 3  # consecutive failures of one job kind in one round before the loop pauses
NOT_FAILURES = ("CANCELLED", "INTERRUPTED")  # the user stopped it: reported, but not counted


@dataclass
class Project:
    name: str
    created: str = field(default_factory=now_iso)
    spec_sha256: str = ""
    base_model: str = defaults.BASE_MODEL
    base_revision: str = defaults.BASE_REVISION
    state: str = "spec"
    round: int = 0
    champion_round: int | None = None
    consecutive_rejections: int = 0
    active_job: str | None = None
    pre_job_state: str | None = None
    overrides: dict[str, Any] = field(default_factory=dict)
    pause_reason: str | None = None
    # The last failed/cancelled/stale job {id, kind, round, code, message, hint, ts}; `ftm next` reports it
    # until a new job starts. failure_streak counts consecutive failures of one kind in one round.
    last_job: dict[str, Any] | None = None
    failure_streak: dict[str, Any] = field(default_factory=dict)
    resume_state: str | None = None  # where `ftm resume` returns after a repeated-failure pause
    history: list[dict[str, Any]] = field(default_factory=list)

    # ---- persistence ------------------------------------------------------
    @classmethod
    def load(cls, pp: ProjectPaths) -> "Project":
        raw = read_json(pp.project_json)
        if raw is None:
            raise FtmError("NO_PROJECT", f"No project at {pp.root}",
                           hint="Create one with `ftm init <name> --spec spec.yaml`.",
                           next_actions=["ftm status"])
        known = {k: raw[k] for k in cls.__dataclass_fields__ if k in raw}
        return cls(**known)

    def save(self, pp: ProjectPaths) -> None:
        write_json(pp.project_json, asdict(self))

    # ---- transitions --------------------------------------------------------
    def set_state(self, state: str, event: str | None = None) -> None:
        if state not in STATES:
            raise ValueError(f"unknown state {state}")
        self.state = state
        self.history.append({"ts": now_iso(), "event": event or f"state -> {state}"})
        self.history = self.history[-200:]

    def require(self, *states: str, action: str = "") -> None:
        if self.state not in states:
            raise FtmError(
                "WRONG_STATE",
                f"Cannot {action or 'do that'} while project '{self.name}' is in state '{self.state}'"
                f" (needs {' or '.join(states)}).",
                hint="Run `ftm next` to see what the project needs now.",
                next_actions=[f"ftm next --project {self.name}"],
            )

    def begin_job(self, kind: str, job_id: str) -> None:
        running, _ = JOB_STATES[kind]
        self.pre_job_state = self.state
        self.active_job = job_id
        self.last_job = None
        self.set_state(running, f"{kind} job {job_id} started")

    def abort_job(self, kind: str, job_id: str, last_job: dict[str, Any] | None = None) -> None:
        """Undo begin_job when the job could not even be started (not counted as a job failure)."""
        self.set_state(self.pre_job_state or "spec", f"{kind} job {job_id} could not start")
        self.active_job = None
        self.pre_job_state = None
        self.last_job = last_job

    def end_job(self, kind: str, ok: bool, detail: str = "", error: dict[str, Any] | None = None,
                job_id: str | None = None, other_round: int | None = None) -> None:
        """`other_round`: the job ran for another round (champion re-eval); a failure is reported but never
        counts toward this round's failure streak, so it cannot pause the loop or replace resume_state."""
        _, done = JOB_STATES[kind]
        if ok:
            self.set_state(done, f"{kind} job done {detail}".strip())
            self.failure_streak = {}
        else:
            back = self.pre_job_state or "spec"
            self.set_state(back, f"{kind} job failed {detail}".strip())
            self._record_failure(kind, back, error or {}, job_id or self.active_job, other_round)
        self.active_job = None
        self.pre_job_state = None

    def _record_failure(self, kind: str, back: str, error: dict[str, Any], job_id: str | None,
                        other_round: int | None = None) -> None:
        code = str(error.get("code") or "FAILED")
        self.last_job = {"id": job_id, "kind": kind, "round": self.round if other_round is None else other_round,
                         "code": code, "message": error.get("message") or "", "hint": error.get("hint") or "",
                         "ts": now_iso()}
        if code in NOT_FAILURES or other_round is not None:
            return
        s = self.failure_streak or {}
        same = s.get("kind") == kind and s.get("round") == self.round
        count = int(s.get("count") or 0) + 1 if same else 1
        self.failure_streak = {"kind": kind, "round": self.round, "code": code, "count": count}
        if count >= REPEATED_FAILURE_LIMIT:  # §5: repeated failure pauses the loop until the user decides
            self.pause_reason = f"repeated failure: {code}"
            self.resume_state = back
            self.set_state("paused", f"{kind} failed {count} times in a row in round {self.round}; "
                                     f"paused: {self.pause_reason}")


# ---- ledger & registry --------------------------------------------------------
def ledger_append(pp: ProjectPaths, entry: dict[str, Any]) -> None:
    append_jsonl(pp.ledger, {"ts": now_iso(), **entry})


def registry_load(paths: Paths) -> dict[str, Any]:
    return read_json(paths.registry, default={"projects": {}}) or {"projects": {}}


def registry_update(paths: Paths, name: str, **fields: Any) -> None:
    reg = registry_load(paths)
    entry = reg["projects"].setdefault(name, {})
    entry.update(fields)
    entry["updated"] = now_iso()
    write_json(paths.registry, reg)


def load_project(paths: Paths, name: str | None) -> tuple[Project, ProjectPaths]:
    """Load a project by name, or the only/most recently updated one when name is None."""
    if not name:
        names = paths.list_projects()
        if not names:
            raise FtmError("NO_PROJECT", "No ftm projects yet.",
                           hint="Start one with the ftm:start skill, or `ftm init <name> --spec spec.yaml`.")
        if len(names) == 1:
            name = names[0]
        else:
            def mtime(n: str) -> float:
                p: Path = paths.project(n).project_json
                return p.stat().st_mtime if p.exists() else 0.0
            name = max(names, key=mtime)
    pp = paths.project(name)
    return Project.load(pp), pp
