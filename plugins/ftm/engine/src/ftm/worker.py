"""Detached job runner: `python -m ftm.worker <home>/jobs/<id>.json` (ARCHITECTURE §6).

Runs in the train venv (or the light env for `setup` / `selftest`). Heavy modules are imported
inside `dispatch` only, so importing this module never pulls in torch.
"""

from __future__ import annotations

import sys
import time
import traceback
from pathlib import Path
from typing import Any

from .jobs import JobContext, release_project, wait_for_launch
from .paths import Paths
from .util import FtmError


def run_selftest(ctx: JobContext, args: dict[str, Any]) -> dict[str, Any]:
    """Sleep `seconds` in `steps` progress steps; optionally fail (FtmError) or crash (RuntimeError)."""
    seconds = float(args.get("seconds", 2.0))
    steps = max(1, int(args.get("steps", 4)))
    for i in range(1, steps + 1):
        time.sleep(seconds / steps)
        ctx.progress(i, steps, f"selftest step {i}/{steps}")
        if args.get("fail") and i >= max(1, steps // 2):
            raise FtmError(str(args.get("fail_code", "SELFTEST_FAIL")), "selftest failed on purpose",
                           hint="This is the expected failure path of the selftest.", retryable=True)
        if args.get("crash") and i >= max(1, steps // 2):
            raise RuntimeError("selftest crashed on purpose")
    return {"slept_s": seconds, "steps": steps}


def dispatch(ctx: JobContext, paths: Paths, job: dict[str, Any]) -> dict[str, Any] | None:
    kind, args = job.get("kind"), job.get("args") or {}
    if kind == "selftest":
        return run_selftest(ctx, args)
    if kind == "setup":
        from . import setup_env
        return setup_env.run(ctx, paths, args)
    if kind in ("train", "export", "eval"):
        pp = paths.project(job["project"])
        rnd = int(job["round"])
        if kind == "train":
            from . import train
            return train.run(ctx, paths, pp, rnd, args)
        if kind == "export":
            from . import export
            return export.run(ctx, paths, pp, rnd, args)
        from . import evaluate
        return evaluate.run(ctx, paths, pp, rnd, args)
    raise FtmError("BAD_ARGS", f"Unknown job kind {kind!r}", hint="The job record is corrupt; start it again.")


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: python -m ftm.worker <job.json>", file=sys.stderr)
        return 2
    path = Path(argv[0]).resolve()
    try:
        job = wait_for_launch(path)
    except Exception as e:  # noqa: BLE001 - we cannot even read our record, so nothing to update
        print(f"ftm.worker: cannot read job record {path}: {e}", file=sys.stderr, flush=True)
        return 2
    if job.get("status") != "queued":  # e.g. cancelled before we started: never resurrect it
        print(f"ftm.worker: job {job.get('id')} is {job.get('status')!r}, not queued; not running it",
              file=sys.stderr, flush=True)
        return 1
    paths = Paths(path.parent.parent)  # <home>/jobs/<id>.json
    ctx = JobContext(path, job)
    ctx.mark_running()
    ctx.start_heartbeat()
    ctx.log(f"job {ctx.job_id} ({ctx.kind}) started, pid {ctx.job['pid']}, python {sys.executable}")

    status, result, error = "failed", None, None
    try:
        result = dispatch(ctx, paths, job)
        if result is None:
            result = {}
        elif not isinstance(result, dict):
            result = {"value": result}
        status = "done"
    except FtmError as e:
        ctx.log(f"FAILED [{e.code}] {e.message}" + (f" | hint: {e.hint}" if e.hint else ""))
        error = {"code": e.code, "message": e.message, "hint": e.hint, "retryable": e.retryable}
    except KeyboardInterrupt:
        ctx.log("interrupted")
        status = "cancelled"
        error = {"code": "INTERRUPTED", "message": "The job was interrupted.",
                 "hint": "Nothing was kept from this run; start it again.", "retryable": True}
    except BaseException as e:  # noqa: BLE001 - a crash must still produce a final status
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        error = {"code": "CRASH", "message": f"{type(e).__name__}: {e}",
                 "hint": "Unexpected error; the traceback is in the job log (`ftm job status <id>`).",
                 "retryable": False}
    finally:
        ok = status == "done"
        # Project state first, so a caller that sees the final job status also sees the new state.
        try:
            detail = ctx.job_id if ok else f"{ctx.job_id}: {(error or {}).get('code', status)}"
            # with the error, so the project records it as last_job for `ftm next` (§5)
            new_state = release_project(paths, {**job, "error": error}, ok, detail)
            if new_state:
                ctx.log(f"project state -> {new_state}")
        except Exception as e:  # noqa: BLE001
            ctx.log(f"could not update project state: {e}")
        try:
            ctx.finish(status, result=result, error=error)
        except Exception as e:  # noqa: BLE001
            ctx.log(f"could not write final job status: {e}")
    ctx.log(f"job {ctx.job_id} {status}")
    return 0 if status == "done" else 1


if __name__ == "__main__":
    sys.exit(main())
