"""Builders for fake projects and round directories (used by the judging/rating/scoring/decide tests)."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from ftm.paths import Paths, ProjectPaths
from ftm.project import Project
from ftm.util import write_json, write_jsonl

SPEC: dict[str, Any] = {
    "name": "demo",
    "task": "Summarise a note as one line starting with ok.",
    "system_prompt": "Reply with one line.",
    "preferences": "short and direct",
    "output_format": "text",
    "checks": [{"type": "max_chars", "value": 80},
               {"type": "regex", "pattern": "^ok", "name": "starts_ok"}],
    "rubric": [{"id": "accuracy", "description": "faithful", "anchors": {"1": "wrong", "5": "exact"}, "weight": 2},
               {"id": "style", "description": "concise", "anchors": {"1": "rambling", "5": "crisp"}, "weight": 1}],
    "acceptance_criteria": [
        {"id": "AC-001", "description": "checks pass", "verify": "check", "metric": "check_pass_rate", "threshold": 0.5},
        {"id": "AC-002", "description": "accurate", "verify": "judge", "metric": "rubric:accuracy", "threshold": 0.5},
        {"id": "AC-003", "description": "starts with ok", "verify": "check", "metric": "check:starts_ok", "threshold": 0.9},
        {"id": "AC-004", "description": "user likes it", "verify": "human", "metric": "quality", "threshold": 0.6},
    ],
    "generation": {"temperature": 0.2, "max_tokens": 64, "num_ctx": 1024},
    "targets": {"min_tokens_per_sec": 15},
}

CHECK_NAMES = ("max_chars", "starts_ok")


def spec(**over: Any) -> dict[str, Any]:
    s = copy.deepcopy(SPEC)
    s.update(over)
    return s


def golden_input(i: int) -> str:
    return f"Meeting note number {i}: the quarterly budget review moved to Thursday afternoon with Dana and Lee."


def make_project(tmp_path: Path, state: str = "evaluated", round: int = 0,
                 champion_round: int | None = None, n_golden: int = 0) -> tuple[Paths, ProjectPaths, Project]:
    paths = Paths(tmp_path / "home")
    pp = paths.project("demo")
    pp.root.mkdir(parents=True, exist_ok=True)
    project = Project(name="demo", state=state, round=round, champion_round=champion_round)
    project.save(pp)
    if n_golden:
        write_jsonl(pp.golden, [{"id": f"g{i:03d}", "source": "real",
                                 "messages": [{"role": "system", "content": "Reply with one line."},
                                              {"role": "user", "content": golden_input(i)},
                                              {"role": "assistant", "content": f"ok note {i}"}]}
                                for i in range(n_golden)])
    return paths, pp, project


def out_row(i: int, output: str | None = None, passed: tuple[bool, bool] = (True, True), source: str = "real",
            tps: float | None = 30.0, details: dict[str, str] | None = None) -> dict[str, Any]:
    checks = dict(zip(CHECK_NAMES, passed))
    return {"id": f"g{i:03d}", "source": source, "input": golden_input(i), "reference": f"ok note {i}",
            "output": output if output is not None else f"ok note {i}", "checks": checks,
            "check_pass": all(passed), "check_score": sum(passed) / len(passed),
            "check_details": details or {}, "latency_s": 0.5, "tokens_per_sec": tps}


def write_outputs(pp: ProjectPaths, round: int, rows: list[dict[str, Any]], tps: float | None = 30.0) -> None:
    rd = pp.round_dir(round)
    write_jsonl(rd / "eval" / "outputs.jsonl", rows)
    summary = {"n": len(rows), "check_pass_rate": sum(r["check_pass"] for r in rows) / max(1, len(rows))}
    if tps is not None:
        summary["tokens_per_sec"] = tps
    write_json(rd / "eval" / "summary.json", summary)


def write_judgments(pp: ProjectPaths, round: int, rows: list[dict[str, Any]]) -> None:
    write_jsonl(pp.round_dir(round) / "judge" / "judgments.jsonl", rows)


def judgment(i: int, acc: int, style: int, champ: tuple[int, int] | None = None, pref: str | None = None,
             evidence: str = "") -> dict[str, Any]:
    return {"id": f"g{i:03d}", "candidate_scores": {"accuracy": acc, "style": style},
            "champion_scores": None if champ is None else {"accuracy": champ[0], "style": champ[1]},
            "preference": pref, "evidence": evidence}


class FakeOllama:
    """Records copies/deletes; `models` is what exists."""

    def __init__(self, models: set[str] | None = None, fail_copy: bool = False):
        self.models = set(models or ())
        self.copies: list[tuple[str, str]] = []
        self.deleted: list[str] = []
        self.fail_copy = fail_copy

    def copy(self, source: str, destination: str) -> None:
        if self.fail_copy:
            raise ConnectionError("connection refused")
        self.copies.append((source, destination))
        self.models.add(destination)

    def delete(self, model: str) -> bool:
        if model not in self.models:
            return False
        self.models.discard(model)
        self.deleted.append(model)
        return True
