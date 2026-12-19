"""`ftm` command line: every command prints one JSON envelope (ARCHITECTURE §13).

The CLI owns the project state machine (§5). Heavy work runs as detached jobs (§6); the worker
moves the state forward when a job ends. `ftm next` is the single place that tells Claude what
to do now, so a cold session can always resume.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import traceback
from pathlib import Path
from typing import Any, Callable

from . import defaults
from .paths import Paths, resolve_home, home_warnings, move_home_hint, load_config, save_config
from .project import JOB_STATES, RUNNING_STATES, Project, ledger_append, load_project, registry_load
from .util import Envelope, FtmError, emit, read_json, read_jsonl, write_json, now_iso, gb, dir_size, stamp

CMD = "ftm"  # how next_actions refer to the CLI; skills prefix it with their uv invocation


# ---------------------------------------------------------------------------- helpers
def _paths(args: argparse.Namespace) -> Paths:
    home = args.home if getattr(args, "home", None) else None
    return Paths(resolve_home(home or None))


def _proj(args: argparse.Namespace) -> tuple[Paths, Project, Any]:
    paths = _paths(args)
    project, pp = load_project(paths, getattr(args, "project", None))
    return paths, project, pp


def _spec(pp):
    from .spec import load_spec
    return load_spec(pp.spec)


def _p(project: Project) -> str:
    return f"--project {project.name}"


def _round_arg(args: argparse.Namespace, project: Project) -> int:
    r = getattr(args, "round", None)
    return project.round if r is None else int(r)


def _check_round(project: Project, r: int) -> None:
    if r != project.round:
        raise FtmError("WRONG_ROUND", f"Project '{project.name}' is on round {project.round}, not {r}.",
                       hint="Omit --round to use the current round, or run `ftm next`.",
                       next_actions=[f"{CMD} next {_p(project)}"])


def _start(paths: Paths, project: Project, pp, kind: str, r: int, job_args: dict) -> Envelope:
    from . import jobs
    if kind in ("train", "export", "eval") and not paths.train_python.exists():
        raise FtmError("NO_TRAIN_ENV", "The training environment is not installed.",
                       hint="Run `ftm setup` and wait for the job to finish.", next_actions=[f"{CMD} setup"])
    jobs.assert_idle(paths)
    # No file lock: re-read project.json right before claiming it, so a second job-starting command
    # that raced us since our load sees our claim (or we see its) instead of overwriting it.
    disk = Project.load(pp)
    if disk.active_job or disk.state != project.state:
        raise FtmError("BUSY", f"Project '{project.name}' changed meanwhile (state {disk.state}, job "
                       f"{disk.active_job or 'none'}).", hint="Another ftm command is working on it; run "
                       "`ftm next` and follow it.", retryable=True, next_actions=[f"{CMD} next {_p(project)}"])
    # Record the job id on the project before the worker exists: the worker only releases the project
    # state when project.active_job matches its own id, so a fast job must never find "pending".
    jid = jobs.new_job_id(kind, project.name, r)
    if jobs.job_path(paths, jid).exists():
        jid = f"{jid}-{now_iso().replace(':', '').replace('-', '')[-6:]}"
    prev_last_job = project.last_job
    project.begin_job(kind, jid)
    project.save(pp)
    try:
        job = jobs.start_job(paths, kind, project.name, r, job_args, job_id=jid)
    except BaseException:
        # Roll back from a fresh read, and only if the project is still ours: never clobber a
        # concurrent command's job claim with our stale in-memory copy.
        try:
            disk = Project.load(pp)
        except FtmError:
            disk = None
        if disk is not None and disk.active_job == jid:
            disk.abort_job(kind, jid, last_job=prev_last_job)
            disk.save(pp)
        raise
    return Envelope(status="running", summary=f"Started {kind} job {job['id']} for round {r}.",
                    data={"job": job},
                    next_actions=[f"{CMD} job wait {job['id']}"], artifacts=[job.get("log", "")])


# ---------------------------------------------------------------------------- commands
def cmd_doctor(args) -> Envelope:
    from .hardware import detect, doctor_summary
    paths = _paths(args)
    hw = detect(paths.home)
    status, summary, nxt = doctor_summary(hw)
    data = {"home": str(paths.home), "hardware": hw,
            "train_env_installed": paths.train_python.exists()}
    try:
        from .profile import resolve_train_config
        if not hw.get("blockers"):
            data["train_config_preview"] = resolve_train_config(hw, [], {}, None).__dict__
    except FtmError as e:
        data["train_config_preview_error"] = e.message
    if not paths.train_python.exists() and status == "ok":
        nxt = [f"{CMD} setup"] + list(nxt)
    return Envelope(status=status, summary=summary, data=data, next_actions=nxt)


def cmd_setup(args) -> Envelope:
    from . import jobs
    from .hardware import detect, setup_blockers
    from .setup_env import plan_setup
    paths = _paths(args)
    for w in home_warnings(paths.home):
        raise FtmError("HOME_PATH", w, hint=move_home_hint(paths.home) + " Then run `ftm setup` again.")
    hw = detect(paths.home)
    blockers = setup_blockers(hw)  # train-scope blockers (busy GPU, Ollama down) do not stop an install
    if blockers and not args.force:
        return Envelope(status="needs_action", summary="Doctor found blockers; fix them before setup.",
                        data={"blockers": blockers}, next_actions=[f"{CMD} doctor"])
    plan = plan_setup(hw, paths)
    if args.dry_run:
        return Envelope(summary="Setup plan (dry run).", data={"plan": plan})
    job = jobs.start_job(paths, "setup", None, None, {"accelerator": hw.get("accelerator")})
    return Envelope(status="running", summary=f"Started setup job {job['id']} (downloads ~"
                    f"{defaults.TRAIN_VENV_GB + defaults.BASE_DOWNLOAD_GB:.0f} GB the first time).",
                    data={"job": job, "plan": plan}, next_actions=[f"{CMD} job wait {job['id']}"],
                    artifacts=[job.get("log", "")])


def cmd_config(args) -> Envelope:
    cfg = load_config()
    if args.action == "set":
        if args.key != "home":
            raise FtmError("BAD_CONFIG", f"Unknown config key {args.key!r}", hint="Supported: home")
        p = Path(args.value).expanduser().resolve()
        warns = home_warnings(p)
        if warns:
            raise FtmError("HOME_PATH", warns[0], hint="Pick a shorter path.")
        cfg["home"] = str(p)
        save_config(cfg)
        effective = resolve_home(None)
        if effective != p:  # FTM_HOME (the plugin's `home` option) outranks the config file
            return Envelope(status="needs_action", summary=f"Saved home = {p}, but ftm still uses {effective} "
                            "because FTM_HOME is set.", data={**cfg, "resolved_home": str(effective)},
                            next_actions=["change the plugin's `home` option (`/plugin`, ftm, configure) or "
                                          "unset FTM_HOME"])
        return Envelope(summary=f"home = {p}", data=cfg)
    return Envelope(summary=f"home = {resolve_home(None)}", data={**cfg, "resolved_home": str(resolve_home(None))})


def cmd_init(args) -> Envelope:
    from .spec import load_spec, spec_sha256, SPEC_TEMPLATE
    paths = _paths(args)
    if args.template:
        return Envelope(summary="spec.yaml template", data={"template": SPEC_TEMPLATE})
    if not args.spec:
        raise FtmError("NO_SPEC", "init needs --spec <path to spec.yaml>",
                       hint="Write spec.yaml from the interview (see `ftm init --template`).")
    spec = load_spec(Path(args.spec))
    name = args.name or spec.name
    pp = paths.project(name)
    if pp.project_json.exists() and not args.force:
        raise FtmError("EXISTS", f"Project '{name}' already exists.",
                       hint="Use another name, or --force to archive it and start over.",
                       next_actions=[f"{CMD} next --project {name}"])
    spec_bytes = Path(args.spec).read_bytes()  # it may live inside the project folder we archive below
    archived = _archive_project(paths, name, pp) if args.force and pp.root.exists() else None
    for sub in ("data/real", "data/synthetic", "data/feedback", "rounds"):
        (pp.root / sub).mkdir(parents=True, exist_ok=True)
    if archived or Path(args.spec).resolve() != pp.spec.resolve():
        pp.spec.write_bytes(spec_bytes)
    project = Project(name=name, spec_sha256=spec_sha256(pp.spec))
    project.set_state("spec", "project created" + (f" (previous project archived to {archived})" if archived else ""))
    project.save(pp)
    data = {"project": name, "root": str(pp.root)}
    summary = f"Created project '{name}' at {pp.root}."
    if archived:
        data["archived_to"] = str(archived)
        summary += f" The previous project was moved to {archived} (nothing deleted)."
        # The registry must not serve the archived project's champion under the new spec (MCP `ask`).
        reg = registry_load(paths)
        old = reg["projects"].pop(name, None)
        if old is not None:
            write_json(paths.registry, reg)
            data["unregistered_model"] = old.get("latest")
            summary += (f" Its Ollama models ({old.get('latest') or f'ftm-{name}:*'}) stay installed but are no "
                        "longer served; the new project's exports reuse the same tags.")
    return Envelope(summary=summary, data=data,
                    next_actions=[f"{CMD} data add <file> --source real --project {name}",
                                  f"{CMD} data stats --project {name}"])


def _archive_project(paths: Paths, name: str, pp) -> Path:
    """init --force: move the old project folder to projects/<name>.old-<stamp> (never delete it).

    Refuses while one of its jobs runs. The archived project.json is renamed to project.archived.json
    so the archive is not listed as a project (rename both back to restore it)."""
    from . import jobs
    if pp.project_json.exists():
        try:
            _recover_stale(paths, Project.load(pp), pp)  # a dead job must not block forever
        except FtmError:
            pass  # e.g. its job record is gone: then no job of it can be running
        active = [j for j in jobs.list_jobs(paths, name) if j.get("status") in jobs.ACTIVE]
        if active:
            jid = active[0]["id"]
            raise FtmError("BUSY", f"Project '{name}' has a running job ({jid}); not resetting it.",
                           hint="Wait for the job to finish or cancel it, then retry init --force.",
                           retryable=True, next_actions=[f"{CMD} job wait {jid}", f"{CMD} job cancel {jid}"])
    base = paths.projects / f"{name}.old-{stamp()}"
    dest, n = base, 1
    while dest.exists():
        n += 1
        dest = base.with_name(f"{base.name}-{n}")
    try:
        pp.root.rename(dest)
    except OSError as e:
        raise FtmError("ARCHIVE_FAILED", f"Could not move {pp.root} to {dest}: {e}",
                       hint="A file in the project folder is open in another program; close it and retry.",
                       retryable=True) from e
    if (dest / "project.json").exists():
        (dest / "project.json").rename(dest / "project.archived.json")
    return dest


def cmd_data(args) -> Envelope:
    from . import data as D
    paths, project, pp = _proj(args)
    spec = _spec(pp)
    if args.action == "add":
        if project.state in ("training", "exporting", "evaluating"):
            raise FtmError("BUSY", "A job is running; add data after it finishes.", retryable=True)
        rep = D.add_data(pp, spec, Path(args.path), args.source, round=args.round)
        st = "ok" if not rep.get("invalid") else "needs_action"
        return Envelope(status=st, summary=f"Added {rep.get('added', 0)} {args.source} rows"
                        f" ({rep.get('invalid_count', len(rep.get('invalid') or []))} invalid,"
                        f" {rep.get('duplicate_count', 0)} duplicates).",
                        data=rep, next_actions=[f"{CMD} data stats {_p(project)}"])
    if args.action == "stats":
        return Envelope(summary="Data stats", data=D.data_stats(pp), next_actions=[f"{CMD} next {_p(project)}"])
    if args.action == "freeze-golden":
        project.require("spec", "golden_frozen", action="freeze the golden set")
        if project.state == "golden_frozen" and not args.force:
            raise FtmError("FROZEN", "The golden set is already frozen.",
                           hint="It must stay fixed so rounds are comparable. Use --force only before the baseline.")
        rep = D.freeze_golden(pp, spec, size=args.size, force=args.force)
        project.set_state("golden_frozen", f"golden frozen ({rep.get('count')} items)")
        project.save(pp)
        return Envelope(summary=f"Froze {rep.get('count')} golden items.", data=rep,
                        next_actions=[f"{CMD} baseline {_p(project)}"])
    if args.action == "extend-golden":
        if project.state in RUNNING_STATES:
            raise FtmError("BUSY", "A job is running; extend the exam after it finishes.", retryable=True,
                           next_actions=[f"{CMD} job wait {project.active_job}"] if project.active_job else [])
        src = args.file or args.path
        if not src or not args.tag:
            raise FtmError("BAD_ARGS", "extend-golden needs --file <items.jsonl> and --tag extN.",
                           hint="e.g. `ftm data extend-golden --file exam_ext1.jsonl --tag ext1 --dry-run`.")
        rep = D.extend_golden(pp, spec, Path(src), args.tag, dry_run=args.dry_run, provenance=args.provenance)
        if args.dry_run:
            return Envelope(summary=f"Dry run: {rep['count']} item(s) would become golden extension {args.tag} "
                            f"({len(rep['warnings'])} warning(s)).", data=rep,
                            next_actions=[f"{CMD} data extend-golden --file {src} --tag {args.tag} {_p(project)}"])
        ledger_append(pp, {"event": "golden_extended", "tag": args.tag, "count": rep["count"],
                           "sha256": rep["sha256"]})
        nxt = [f"{CMD} eval --champion {_p(project)}"] if project.champion_round is not None \
            and _champion_reeval_blocker(pp, project) is None else []
        return Envelope(summary=f"Extended the exam with {rep['count']} item(s) as {args.tag} (separately locked).",
                        data=rep, next_actions=nxt + [f"{CMD} next {_p(project)}"],
                        artifacts=[rep["golden"], rep["lock"]])
    if args.action == "build":
        r = _round_arg(args, project)
        _check_round(project, r)
        project.require("round_planned", "data_built", action="build round data")
        # real_repeat is a TrainConfig override applied at data-build time: champion's carried
        # overrides < this round's plan changes (same order as train.merge_overrides)
        plan = read_json(pp.round_dir(r) / "plan.json", default={}) or {}
        merged = {**(project.overrides or {}), **(plan.get("changes") or {})}
        man = D.build_round_data(pp, spec, r, real_repeat=int(merged.get("real_repeat") or 1))
        n = man.get("unique_rows", man.get("rows", man.get("count", 0)))  # repeated copies are not examples
        if n < defaults.MIN_TRAIN_ROWS:
            return Envelope(status="needs_action", summary=f"Only {n} training rows; need at least "
                            f"{defaults.MIN_TRAIN_ROWS}.", data=man,
                            next_actions=["generate more data with the ftm:data-generator agent",
                                          f"{CMD} data add <file> --source synthetic {_p(project)}"])
        project.set_state("data_built", f"round {r} data built ({n} rows)")
        project.save(pp)
        return Envelope(summary=f"Built round {r} training set: {n} rows.", data=man,
                        next_actions=[f"{CMD} train {_p(project)}"],
                        artifacts=[str(pp.round_dir(r) / "train.jsonl")])
    raise FtmError("BAD_ARGS", f"unknown data action {args.action}")


def cmd_baseline(args) -> Envelope:
    paths, project, pp = _proj(args)
    project.require("golden_frozen", action="start the baseline")
    project.round = 0
    pp.round_dir(0).mkdir(parents=True, exist_ok=True)
    write_json(pp.round_dir(0) / "plan.json", {"round": 0, "hypothesis": "baseline: untuned base model",
                                                "changes": {}, "created": now_iso()})
    return _start(paths, project, pp, "export", 0, {"base_only": True})


def _parse_changes(items: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for it in items or []:
        if "=" not in it:
            raise FtmError("BAD_ARGS", f"--change expects key=value, got {it!r}")
        k, v = it.split("=", 1)
        val: Any = v
        for cast in (int, float):
            try:
                val = cast(v)
                break
            except ValueError:
                continue
        if v.lower() in ("true", "false"):
            val = v.lower() == "true"
        out[k.strip()] = val
    return out


def cmd_plan(args) -> Envelope:
    paths, project, pp = _proj(args)
    project.require("decided", "round_planned", "data_built", action="plan a round")
    # In round_planned / data_built (e.g. the plan makes training fail every time) `ftm plan` re-plans:
    # it replaces the current round's plan.json, keeps the round's data, and returns to round_planned.
    replan = project.state != "decided"
    r = project.round if replan else project.round + 1
    if args.round is not None and int(args.round) != r:
        raise FtmError("WRONG_ROUND", f"The round to {'re-plan' if replan else 'plan'} is {r}.", hint="Omit --round.")
    if r > defaults.MAX_ROUNDS_HARD_CAP:
        raise FtmError("CAP", f"Hard cap of {defaults.MAX_ROUNDS_HARD_CAP} rounds reached.",
                       hint="Start a new project or raise MAX_ROUNDS_HARD_CAP deliberately.")
    if not args.hypothesis or len(args.hypothesis) < 10:
        raise FtmError("NO_HYPOTHESIS", "Each round needs a falsifiable hypothesis (one sentence).",
                       hint="Use the 'Suggested next change' in the last feedback.md.")
    changes = _parse_changes(args.change)
    from .profile import validate_overrides
    hw = None
    if "precision" in changes:  # the only hardware-dependent check; VRAM fit stays the train job's call
        from .hardware import detect
        hw = detect(paths.home)
    changes = validate_overrides(changes, hw)
    plan_file = pp.round_dir(r) / "plan.json"
    previous = (read_json(plan_file, default=None) or None) if replan else None
    project.round = r
    pp.round_dir(r).mkdir(parents=True, exist_ok=True)
    plan = {"round": r, "hypothesis": args.hypothesis, "changes": changes, "created": now_iso()}
    if previous:
        plan["replaces"] = {k: previous.get(k) for k in ("hypothesis", "changes", "created")}
    write_json(plan_file, plan)
    if replan:
        ledger_append(pp, {"event": "replan", "replanned_round": r, "from_state": project.state,
                           "previous": plan.get("replaces"), "hypothesis": args.hypothesis, "changes": changes,
                           "last_job": project.last_job})
        project.failure_streak = {}
        project.set_state("round_planned", f"round {r} re-planned: {args.hypothesis}")
    else:
        project.set_state("round_planned", f"round {r} planned: {args.hypothesis}")
    project.save(pp)
    return Envelope(summary=f"{'Re-planned' if replan else 'Planned'} round {r}."
                    + (" plan.json replaced; the round's data is kept, rebuild the training set." if replan else ""),
                    data=plan, next_actions=["add any new data for this round (ftm data add ...)",
                                             f"{CMD} data build {_p(project)}"])


def cmd_train(args) -> Envelope:
    paths, project, pp = _proj(args)
    r = _round_arg(args, project)
    _check_round(project, r)
    project.require("data_built", action="train")
    return _start(paths, project, pp, "train", r, {"smoke": args.smoke, "max_steps": args.max_steps})


def cmd_export(args) -> Envelope:
    paths, project, pp = _proj(args)
    r = _round_arg(args, project)
    _check_round(project, r)
    if args.reexport:
        # The round's Ollama model was removed after export (decide reports MODEL_MISSING): rebuild it
        # from the kept adapter and return to the same state, keeping eval/judge/rating results.
        project.require("exported", "evaluated", "judged", "rated", action="re-export")
        # Rebuild exactly the quant that was evaluated (measured = served, §1), not a fresh ladder pick.
        prev = read_json(pp.round_dir(r) / "export.json", default={}) or {}
        quant = prev.get("chosen_quant")
        job_args: dict[str, Any] = {"base_only": r == 0, "reexport": True}
        if quant:
            job_args["quants"] = [quant]
        elif project.state != "exported":  # results exist, but we cannot tell which quant they measured
            raise FtmError("NO_EXPORT_RECORD", f"Round {r} has no export.json with a chosen_quant, so a re-export "
                           "could not rebuild the evaluated quantization.",
                           hint="Do not re-export blindly; ask the user whether to start a new round instead.",
                           next_actions=[f"{CMD} next {_p(project)}"])
        return _start(paths, project, pp, "export", r, job_args)
    project.require("trained", action="export")
    return _start(paths, project, pp, "export", r, {"base_only": False})


def cmd_eval(args) -> Envelope:
    paths, project, pp = _proj(args)
    samples = getattr(args, "samples", None)
    if samples is not None and samples < 1:
        raise FtmError("BAD_ARGS", "--samples must be at least 1.", hint="Omit --samples for the default.")
    extra = {} if samples is None else {"samples": int(samples)}
    if getattr(args, "champion", False):
        return _eval_champion(paths, project, pp, extra)
    r = _round_arg(args, project)
    _check_round(project, r)
    project.require("exported", action="evaluate")
    return _start(paths, project, pp, "eval", r, extra)


def _eval_champion(paths: Paths, project: Project, pp, extra: dict) -> Envelope:
    """Re-evaluate the champion on the current exam (after `ftm data extend-golden`) without moving the
    round's state: the job returns to the state it started in (like `export --reexport`)."""
    from .evaluate import exported_model
    if project.state in RUNNING_STATES:
        raise FtmError("BUSY", f"A {project.state} job is running ({project.active_job}).",
                       hint="Re-evaluate the champion after it finishes.", retryable=True,
                       next_actions=[f"{CMD} job wait {project.active_job}"])
    champ = project.champion_round
    if champ is None:
        raise FtmError("NO_CHAMPION", f"Project '{project.name}' has no champion yet.",
                       hint="The champion is set by `ftm decide` (round 0, the baseline, is the first one); "
                            "until then there is nothing to re-evaluate.", next_actions=[f"{CMD} next {_p(project)}"])
    try:
        exported_model(pp, champ)
    except FtmError as e:
        hint = ("The baseline's export record is gone, so its model cannot be named. Re-run the baseline "
                "only in a new project; here, let the next accepted round become the champion."
                if champ == 0 else
                f"Champion round {champ} has no export.json naming its Ollama model; restore it from a backup.")
        raise FtmError("NOT_EXPORTED", f"Champion round {champ} has no exported model to re-evaluate.",
                       hint=hint, next_actions=[f"{CMD} next {_p(project)}"]) from e
    blocker = _champion_reeval_blocker(pp, project)
    if blocker:
        raise FtmError("CANDIDATE_ON_OLD_EXAM", blocker,
                       hint=f"Finish round {project.round} on the exam it was evaluated on (judge, rate, `ftm decide`); "
                            "re-evaluating the champion now would make the two rounds incomparable. Then run "
                            "`ftm eval --champion`.", next_actions=[f"{CMD} next {_p(project)}"])
    return _start(paths, project, pp, "eval", champ, {**extra, "champion_reeval": True})


def _champion_reeval_blocker(pp, project: Project) -> str | None:
    """Why `ftm eval --champion` must wait, or None: the current round was evaluated on an older exam and
    still awaits its decision against the champion's matching eval."""
    from .data import eval_golden_versions, eval_summary, golden_versions
    state = project.resume_state if project.state == "paused" else project.state
    r = project.round
    if r == project.champion_round or state not in ("evaluated", "judged", "rated"):
        return None
    if not (pp.round_dir(r) / "eval" / "summary.json").exists():
        return None
    if eval_golden_versions(pp, r, eval_summary(pp, r)) == golden_versions(pp):
        return None
    return (f"Round {r} ({state}) was evaluated before the exam changed; its decision compares it with the "
            "champion's eval on that same exam.")


def cmd_judge(args) -> Envelope:
    from . import judging
    paths, project, pp = _proj(args)
    spec = _spec(pp)
    r = _round_arg(args, project)
    _check_round(project, r)
    if args.action == "packet":
        project.require("evaluated", "judged", action="build judge packets")
        rep = judging.make_packets(pp, spec, r, batch_size=args.batch_size)
        return Envelope(summary=f"Wrote {len(rep.get('packets', []))} judge packet(s) for round {r}.", data=rep,
                        next_actions=["spawn one ftm:judge agent per packet file (in parallel)",
                                      f"{CMD} judge record --file <judgments.json> {_p(project)}"],
                        artifacts=rep.get("packets", []))
    if args.action == "record":
        project.require("evaluated", "judged", action="record judgments")
        rep = judging.record_judgments(pp, spec, r, Path(args.file), allow_partial=args.allow_partial)
        complete = rep.get("complete", not rep.get("missing"))
        if complete:
            project.set_state("judged", f"round {r} judged")
            project.save(pp)
            return Envelope(summary=f"Recorded judgments for round {r}.", data=rep,
                            next_actions=[f"{CMD} rate sample {_p(project)}"])
        return Envelope(status="needs_action", summary=f"{len(rep.get('missing', []))} items still unjudged.",
                        data=rep, next_actions=["judge the remaining items, then record again"])
    raise FtmError("BAD_ARGS", f"unknown judge action {args.action}")


def cmd_rate(args) -> Envelope:
    from . import rating
    paths, project, pp = _proj(args)
    spec = _spec(pp)
    r = _round_arg(args, project)
    _check_round(project, r)
    if args.action == "sample":
        project.require("judged", action="sample items for the user")
        rep = rating.sample_for_rating(pp, spec, r, k=args.k)
        return Envelope(summary=f"{len(rep.get('items', []))} items for the user to rate.", data=rep,
                        next_actions=["show each item to the user and ask Good / Okay / Bad (+ comment or correction)",
                                      f"{CMD} rate record --file <ratings.json> {_p(project)}",
                                      f"{CMD} rate record --skip {_p(project)}"])
    if args.action == "record":
        project.require("judged", "rated", action="record ratings")
        rep = rating.record_ratings(pp, r, Path(args.file) if args.file else None, skip=args.skip, veto=args.veto)
        project.set_state("rated", f"round {r} rated{' (skipped)' if args.skip else ''}")
        project.save(pp)
        return Envelope(summary=f"Recorded ratings for round {r}.", data=rep,
                        next_actions=[f"{CMD} decide {_p(project)}"])
    raise FtmError("BAD_ARGS", f"unknown rate action {args.action}")


def cmd_decide(args) -> Envelope:
    from . import decide as DEC
    paths, project, pp = _proj(args)
    spec = _spec(pp)
    r = _round_arg(args, project)
    _check_round(project, r)
    project.require("rated", action="decide")
    rep = DEC.decide(paths, pp, project, spec, r)
    accepted = rep.get("accepted")
    if accepted and r > 0:
        # The next round changes ONE thing on top of the champion, so keep the champion's changes.
        plan = read_json(pp.round_dir(r) / "plan.json", default={}) or {}
        carried = {k: v for k, v in (plan.get("changes") or {}).items() if k not in ("smoke", "max_steps")}
        if carried:
            project.overrides = {**(project.overrides or {}), **carried}
            rep["overrides"] = project.overrides
    project.save(pp)
    fb = pp.round_dir(r) / "feedback.md"
    if project.state == "paused":
        return Envelope(status="needs_action", summary=f"Round {r} {'accepted' if accepted else 'rejected'}; "
                        f"loop paused: {project.pause_reason}", data=rep,
                        next_actions=["ask the user whether to continue, change strategy, or stop",
                                      f"{CMD} resume {_p(project)}"], artifacts=[str(fb)])
    return Envelope(summary=f"Round {r} {'ACCEPTED — new champion' if accepted else 'rejected — champion kept'}.",
                    data=rep, next_actions=[f"read {fb}", f"{CMD} plan --hypothesis \"...\" {_p(project)}"],
                    artifacts=[str(fb)])


def cmd_resume(args) -> Envelope:
    paths, project, pp = _proj(args)
    project.require("paused", action="resume")
    back = project.resume_state  # set only by a repeated-failure pause: go back to where the job failed
    project.pause_reason = None
    project.resume_state = None
    project.failure_streak = {}
    if back:
        project.set_state(back, "resumed by user")
        project.save(pp)
        return Envelope(summary=f"Loop resumed in state {back}.", data={"state": back},
                        next_actions=[f"{CMD} next {_p(project)}"])
    project.consecutive_rejections = 0
    project.set_state("decided", "resumed by user")
    project.save(pp)
    return Envelope(summary="Loop resumed.", next_actions=[f"{CMD} plan --hypothesis \"...\" {_p(project)}"])


def _job_view(paths: Paths, job_id: str) -> dict:
    from . import jobs
    st = jobs.job_status(paths, job_id)
    if st.get("status") in ("failed", "stale"):
        st["log_tail"] = jobs.tail_log(paths, job_id, 30)
    return st


def _recover_stale(paths: Paths, project: Project, pp) -> dict | None:
    """If the project's active job is stale or finished without the worker updating state, repair it."""
    if not project.active_job:
        return None
    try:
        st = _job_view(paths, project.active_job)
    except FtmError as e:
        if e.code != "NO_JOB" or project.state not in RUNNING_STATES:
            raise
        # The job record is gone (deleted or never written): nothing can finish this job, so release it.
        jid = project.active_job
        kind = next((k for k, (running, _) in JOB_STATES.items() if running == project.state), None)
        project.end_job(kind, ok=False, detail="recovered (job record missing)",
                        error={"code": "NO_JOB", "message": e.message,
                               "hint": "The job record disappeared; start the step again."},
                        job_id=jid)
        project.save(pp)
        return {"id": jid, "kind": kind, "status": "stale",
                "error": {"code": "NO_JOB", "message": e.message}}
    kind = st.get("kind")
    if st.get("status") in ("stale", "failed", "cancelled") and project.state in RUNNING_STATES:
        from . import jobs
        project.end_job(kind, ok=False, detail=f"recovered ({st.get('status')})", error=st.get("error"),
                        job_id=st.get("id"), other_round=jobs.other_round(st))
        project.save(pp)
    elif st.get("status") == "done" and project.state in ("training", "exporting", "evaluating"):
        from . import jobs
        if jobs.keeps_state(st):
            # smoke / reexport / champion re-eval: never advance the state (see jobs.release_project)
            project.set_state(project.pre_job_state or "data_built", f"{kind} job done (recovered; state kept)")
            project.active_job = None
            project.pre_job_state = None
        else:
            project.end_job(kind, ok=True, detail="recovered (done)")
        project.save(pp)
    return st


NEXT = {
    "spec": "Add data: import the user's real examples and generate synthetic ones, then freeze the golden set.",
    "golden_frozen": "Run the baseline (round 0: the untuned base model).",
    "round_planned": "Add any new data for this round, then build the training set.",
    "data_built": "Start training.",
    "trained": "Export the trained adapter to Ollama.",
    "exported": "Evaluate the exported model on the golden set.",
    "evaluated": "Build judge packets and run one ftm:judge agent per packet.",
    "judged": "Ask the user to spot-check ~5 outputs (or skip if they are away).",
    "rated": "Decide: accept or reject this round.",
    "decided": "Read feedback.md, pick ONE change, generate targeted data, and plan the next round.",
    "paused": "The loop is paused; ask the user how to proceed.",
}


def cmd_next(args) -> Envelope:
    paths = _paths(args)
    try:
        project, pp = load_project(paths, getattr(args, "project", None))
    except FtmError as e:
        if e.code == "NO_PROJECT":
            ready = paths.train_python.exists()
            return Envelope(status="needs_action", summary="No project yet.",
                            next_actions=([] if ready else [f"{CMD} setup"]) +
                            ["run the interview (ftm:start skill) to write spec.yaml",
                             f"{CMD} init --spec spec.yaml"])
        raise
    job = _recover_stale(paths, project, pp)
    s, r, p = project.state, project.round, _p(project)
    actions = {
        "spec": [f"{CMD} data add <file> --source real {p}", f"{CMD} data add <file> --source synthetic {p}",
                 f"{CMD} data stats {p}", f"{CMD} data freeze-golden {p}"],
        "golden_frozen": [f"{CMD} baseline {p}"],
        "round_planned": [f"{CMD} data build {p}"],
        "data_built": [f"{CMD} train {p}"],
        "trained": [f"{CMD} export {p}"],
        "exported": [f"{CMD} eval {p}"],
        "evaluated": [f"{CMD} judge packet {p}"],
        "judged": [f"{CMD} rate sample {p}", f"{CMD} rate record --skip {p}"],
        "rated": [f"{CMD} decide {p}"],
        "decided": [f"read {pp.round_dir(r) / 'feedback.md'}", f"{CMD} plan --hypothesis \"...\" --change k=v {p}"],
        "paused": [f"{CMD} resume {p}"],
    }
    # The round's Ollama model can vanish after export (`ollama rm`, store reset): eval/decide then fail
    # with MODEL_MISSING, and only a re-export (same quant, results kept) brings it back.
    reexport = f"{CMD} export --reexport {p}"
    for st_ in ("exported", "evaluated", "judged", "rated"):
        actions[st_].append(f"only if Ollama reports MODEL_MISSING for this round's model: {reexport}")
    if s in RUNNING_STATES:
        jid = project.active_job
        return Envelope(status="running", summary=f"Round {r}: {s} (job {jid}).",
                        data={"project": project.name, "state": s, "round": r, "job": job},
                        next_actions=[f"{CMD} job wait {jid}"])
    data = {"project": project.name, "state": s, "round": r, "champion_round": project.champion_round,
            "consecutive_rejections": project.consecutive_rejections, "pause_reason": project.pause_reason}
    nxt = list(actions.get(s, []))
    champ = project.champion_round
    if champ is not None and (pp.round_dir(champ) / "eval" / "summary.json").exists():
        from .data import eval_golden_versions, eval_summary, golden_versions
        if eval_golden_versions(pp, champ, eval_summary(pp, champ)) != golden_versions(pp):
            data["champion_exam_outdated"] = True
            if _champion_reeval_blocker(pp, project) is None:
                nxt.append(f"the exam changed since the champion's eval (extend-golden): {CMD} eval --champion {p}")
            else:  # the round under way must be decided on the old exam first
                nxt.append(f"after deciding round {r} on the exam it was evaluated on: {CMD} eval --champion {p}")
    lj = project.last_job  # set when a job fails / is cancelled / goes stale; cleared when a job starts
    if lj:
        err = {"code": lj.get("code"), "message": lj.get("message"), "hint": lj.get("hint")}
        status_ = "cancelled" if lj.get("code") in ("CANCELLED", "INTERRUPTED") else \
            "stale" if lj.get("code") == "STALE" else "failed"
        data["last_job_error"] = {**lj, "status": status_, "error": err,
                                  "log_tail": _log_tail(paths, lj.get("id"))}
        if lj.get("code") in ("MODEL_MISSING", "NOT_EXPORTED") and s in ("exported", "evaluated", "judged", "rated") \
                and lj.get("round") in (None, r):  # not a champion re-eval's failure
            nxt = [reexport] + [a for a in nxt if not a.endswith(reexport)]
        if s in ("round_planned", "data_built"):
            nxt.append(f"if this round's plan causes the failure, re-plan it: "
                       f"{CMD} plan --hypothesis \"...\" --change k=v {p}")
    if s == "paused" and project.resume_state:
        data["resume_state"] = project.resume_state
        nxt = ["ask the user how to proceed (the same job kept failing)"] + nxt
    if s == "decided":
        fb = pp.round_dir(r) / "feedback.md"
        data["feedback_md"] = str(fb)
    status = "needs_action" if s == "paused" or lj else "ok"
    summary = NEXT.get(s, s)
    if lj:
        summary = (f"Last {lj.get('kind')} job {data['last_job_error']['status']} [{lj.get('code')}]: "
                   f"{lj.get('message', '')} {lj.get('hint', '')}").strip()
        if s == "paused":
            summary = f"Loop paused ({project.pause_reason}). " + summary
    return Envelope(status=status, summary=summary, data=data, next_actions=nxt)


def _log_tail(paths: Paths, job_id: str | None, n: int = 30) -> str:
    from . import jobs
    try:
        return jobs.tail_log(paths, job_id, n) if job_id else ""
    except (FtmError, OSError):
        return ""


def cmd_status(args) -> Envelope:
    paths = _paths(args)
    reg = registry_load(paths)
    projects = []
    for name in paths.list_projects():
        pp = paths.project(name)
        pj = read_json(pp.project_json, {})
        champ = pj.get("champion_round")
        metrics = read_json(pp.round_dir(champ) / "metrics.json", {}) if champ is not None else {}
        projects.append({"name": name, "state": pj.get("state"), "round": pj.get("round"),
                         "champion_round": champ, "ollama_model": reg["projects"].get(name, {}).get("latest"),
                         "metrics": {k: metrics.get(k) for k in ("score", "check_pass_rate", "quality", "win_rate",
                                                                 "tokens_per_sec", "chosen_quant", "by_criterion")},
                         "ledger_tail": read_jsonl(pp.ledger)[-5:]})
    free = shutil.disk_usage(paths.home if paths.home.exists() else Path.home()).free
    return Envelope(summary=f"{len(projects)} project(s) in {paths.home}.",
                    data={"home": str(paths.home), "disk_free_gb": gb(free), "projects": projects,
                          "train_env_installed": paths.train_python.exists()})


def cmd_report(args) -> Envelope:
    paths, project, pp = _proj(args)
    rounds = []
    for d in sorted(pp.rounds.glob("r[0-9][0-9][0-9]")) if pp.rounds.exists() else []:
        m = read_json(d / "metrics.json", {})
        dec = read_json(d / "decision.json", {})
        plan = read_json(d / "plan.json", {})
        rounds.append({"round": d.name, "hypothesis": plan.get("hypothesis"), "accepted": dec.get("accepted"),
                       "score": m.get("score"), "check_pass_rate": m.get("check_pass_rate"),
                       "quality": m.get("quality"), "win_rate": m.get("win_rate"),
                       "tokens_per_sec": m.get("tokens_per_sec"), "quant": m.get("chosen_quant")})
    return Envelope(summary=f"{project.name}: {len(rounds)} round(s), champion r{project.champion_round}.",
                    data={"project": project.name, "state": project.state, "rounds": rounds,
                          "champion_round": project.champion_round})


def cmd_job(args) -> Envelope:
    from . import jobs
    paths = _paths(args)
    if args.action == "list":
        return Envelope(summary="Jobs", data={"jobs": jobs.list_jobs(paths, getattr(args, "project", None))})
    if not args.job_id:
        raise FtmError("BAD_ARGS", "job id required")
    if args.action == "status":
        st = _job_view(paths, args.job_id)
        return Envelope(status="running" if st.get("status") in ("queued", "running") else "ok",
                        summary=f"Job {args.job_id}: {st.get('status')}", data=st)
    if args.action == "cancel":
        st = jobs.cancel_job(paths, args.job_id)
        if st.get("project"):
            try:
                project, pp = load_project(paths, st["project"])
                _recover_stale(paths, project, pp)
            except FtmError:
                pass
        return Envelope(summary=f"Cancelled job {args.job_id}.", data=st)
    if args.action == "wait":
        st = jobs.wait_job(paths, args.job_id, timeout_s=args.timeout)
        s = st.get("status")
        if s in ("queued", "running"):
            prog = st.get("progress") or {}
            return Envelope(status="running", summary=f"Still running: {prog.get('message', '')} "
                            f"({prog.get('step', '?')}/{prog.get('total', '?')})", data=st,
                            next_actions=[f"{CMD} job wait {args.job_id}"])
        if st.get("project"):
            try:
                project, pp = load_project(paths, st["project"])
                _recover_stale(paths, project, pp)
            except FtmError:
                pass
        if s == "done":
            nxt = [f"{CMD} next --project {st['project']}"] if st.get("project") else [f"{CMD} doctor"]
            return Envelope(summary=f"Job {args.job_id} finished.", data=st, next_actions=nxt)
        st["log_tail"] = jobs.tail_log(paths, args.job_id, 30)
        err = st.get("error") or {}
        return Envelope(status="error", summary=f"Job {args.job_id} {s}: {err.get('message', '')}", data=st,
                        error={"code": err.get("code", s.upper() if s else "JOB"), "hint": err.get("hint", ""),
                               "retryable": err.get("retryable", True)},
                        next_actions=[f"{CMD} next --project {st['project']}"] if st.get("project") else [])
    raise FtmError("BAD_ARGS", f"unknown job action {args.action}")


def cmd_prune(args) -> Envelope:
    """Delete adapters of rounds that are neither champion nor current, and old rounds' temp exports.

    Refuses (BUSY) while any heavy job runs: an export writes and reads rounds/rNNN/export_tmp."""
    from . import jobs
    paths, project, pp = _proj(args)
    try:
        _recover_stale(paths, project, pp)  # a dead job must not block pruning forever
    except FtmError:
        pass
    busy = jobs.running_heavy_jobs(paths)
    if busy or project.state in RUNNING_STATES:
        jid = busy[0]["id"] if busy else project.active_job
        raise FtmError("BUSY", f"A job is running ({jid}); not pruning while it may use these files.",
                       hint="Prune after the job finishes.", retryable=True,
                       next_actions=[f"{CMD} job wait {jid}"] if jid else [f"{CMD} next {_p(project)}"])
    keep = {project.round, project.champion_round}
    freed = 0
    removed = []
    for d in sorted(pp.rounds.glob("r[0-9][0-9][0-9]")) if pp.rounds.exists() else []:
        n = int(d.name[1:])
        subs = () if n == project.round else ("export_tmp",)  # never the current round's work files
        for sub in subs + (("adapter",) if n not in keep else ()):
            t = d / sub
            if t.exists():
                size = dir_size(t)
                if not args.dry_run:
                    shutil.rmtree(t, ignore_errors=True)
                freed += size
                removed.append(str(t))
    return Envelope(summary=f"{'Would free' if args.dry_run else 'Freed'} {gb(freed)} GB.",
                    data={"removed": removed, "freed_gb": gb(freed), "dry_run": args.dry_run})


def cmd_mcp(args) -> Envelope | None:
    from .mcp_server import main as mcp_main
    mcp_main(home=args.home or None)
    return None


# ---------------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="ftm", description="Fine-tune-me engine (JSON envelope output).")
    ap.add_argument("--home", default=None, help="ftm home dir (default: FTM_HOME, ~/.ftm/config.json, ~/ftm)")
    sub = ap.add_subparsers(dest="command", required=True)

    def add(name: str, fn: Callable, help_: str, project: bool = True) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help_)
        p.set_defaults(fn=fn)
        if project:
            p.add_argument("--project", default=None)
        return p

    add("doctor", cmd_doctor, "detect hardware and readiness", project=False)
    p = add("setup", cmd_setup, "install the training environment and base model", project=False)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--force", action="store_true")
    p = add("config", cmd_config, "get/set config", project=False)
    p.add_argument("action", choices=["get", "set"])
    p.add_argument("key", nargs="?", default="home")
    p.add_argument("value", nargs="?")
    p = add("init", cmd_init, "create a project from spec.yaml", project=False)
    p.add_argument("name", nargs="?")
    p.add_argument("--spec")
    p.add_argument("--template", action="store_true")
    p.add_argument("--force", action="store_true",
                   help="move an existing project to projects/<name>.old-<stamp> and start a fresh one")
    p = add("data", cmd_data, "manage data")
    p.add_argument("action", choices=["add", "stats", "freeze-golden", "extend-golden", "build"])
    p.add_argument("path", nargs="?")
    p.add_argument("--source", choices=["real", "synthetic", "feedback"], default="real")
    p.add_argument("--round", type=int, default=None)
    p.add_argument("--size", type=int, default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--file", default=None, help="extend-golden: JSONL of new exam items")
    p.add_argument("--tag", default=None, help="extend-golden: extension tag (ext1, ext2, ...)")
    p.add_argument("--dry-run", action="store_true", help="extend-golden: check only, write nothing")
    p.add_argument("--provenance", default=None, help="extend-golden: who wrote the items and how")
    add("baseline", cmd_baseline, "round 0: export + evaluate the untuned base model")
    p = add("plan", cmd_plan, "plan the next round (one change + hypothesis); in round_planned/data_built "
            "re-plan the current round")
    p.add_argument("--round", type=int, default=None)
    p.add_argument("--hypothesis", default="")
    p.add_argument("--change", action="append", default=[], help="key=value TrainConfig override (repeatable)")
    for name, fn in (("train", cmd_train), ("export", cmd_export), ("eval", cmd_eval)):
        p = add(name, fn, f"start the {name} job")
        p.add_argument("--round", type=int, default=None)
        if name == "export":
            p.add_argument("--reexport", action="store_true",
                           help="rebuild a missing Ollama model for the current round (same quant as "
                                "evaluated), keeping its results")
        if name == "train":
            p.add_argument("--smoke", action="store_true")
            p.add_argument("--max-steps", type=int, default=None)
        if name == "eval":
            p.add_argument("--champion", action="store_true",
                           help="re-evaluate the champion on the current exam (after extend-golden); the "
                                "project state is kept and the old eval moves to eval.prev-*")
            p.add_argument("--samples", type=int, default=None,
                           help=f"answers per golden item when sampling (default {defaults.EVAL_SAMPLES}, "
                                f"max {defaults.EVAL_SAMPLES_MAX}; always 1 at temperature 0)")
    p = add("judge", cmd_judge, "judge packets / record judgments")
    p.add_argument("action", choices=["packet", "record"])
    p.add_argument("--round", type=int, default=None)
    p.add_argument("--file")
    p.add_argument("--batch-size", type=int, default=defaults.JUDGE_BATCH_SIZE)
    p.add_argument("--allow-partial", action="store_true")
    p = add("rate", cmd_rate, "user spot-check")
    p.add_argument("action", choices=["sample", "record"])
    p.add_argument("--round", type=int, default=None)
    p.add_argument("--file")
    p.add_argument("--k", type=int, default=defaults.SPOT_CHECK_K)
    p.add_argument("--skip", action="store_true")
    p.add_argument("--veto", action="store_true")
    p = add("decide", cmd_decide, "accept/reject the round, write feedback.md")
    p.add_argument("--round", type=int, default=None)
    add("next", cmd_next, "what to do now")
    add("resume", cmd_resume, "resume a paused loop")
    add("status", cmd_status, "all projects", project=False)
    add("report", cmd_report, "round history of a project")
    p = add("job", cmd_job, "job status/wait/cancel/list")
    p.add_argument("action", choices=["status", "wait", "cancel", "list"])
    p.add_argument("job_id", nargs="?")
    p.add_argument("--timeout", type=int, default=defaults.WAIT_DEFAULT_SECONDS)
    p = add("prune", cmd_prune, "delete old adapters/temp exports")
    p.add_argument("--dry-run", action="store_true")
    add("mcp", cmd_mcp, "run the MCP server (stdio)", project=False)
    return ap


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass
    ap = build_parser()
    args = ap.parse_args(argv)
    try:
        env = args.fn(args)
        if env is not None:
            emit(env)
        return 0
    except FtmError as e:
        emit(Envelope.from_error(e))
        return 0
    except KeyboardInterrupt:
        emit(Envelope(status="error", summary="Interrupted.", error={"code": "INTERRUPTED", "hint": "", "retryable": True}))
        return 0
    except Exception as e:  # pragma: no cover - crash path
        traceback.print_exc(file=sys.stderr)
        emit(Envelope(status="error", summary=f"ftm crashed: {type(e).__name__}: {e}",
                      error={"code": "CRASH", "hint": "See stderr for the traceback; report it as a bug.",
                             "retryable": False}))
        return 2


if __name__ == "__main__":
    sys.exit(main())
