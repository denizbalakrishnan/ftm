"""Evaluate an exported round on the frozen golden set through Ollama (ARCHITECTURE §7).

`run(ctx, paths, pp, round, args, client=None)` is called by the eval worker. It generates one
answer per golden item with the round's Ollama model (same model + template that is served),
grades it with `ftm.graders.run_checks` and writes `rounds/rNNN/eval/outputs.jsonl` and
`eval/summary.json`. It never touches project state (the worker does, §5).

The pure core (`build_prompt`, `strip_think`, `generation_options`, `evaluate_items`,
`summarize`) is separated from loading/writing so it can be tested with a fake client.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Callable

from . import defaults
from .graders import _as_dict, _sget, resolved_checks, run_checks
from .paths import Paths, ProjectPaths, round_name
from .util import FtmError, log, now_iso, read_json, sha256_text, stamp, write_json, write_jsonl

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
Progress = Callable[[int, int, str], None]


# ---- pure helpers ---------------------------------------------------------------------
def strip_think(text: str | None) -> str:
    """Remove `<think>...</think>` blocks and any dangling think tags; strip whitespace."""
    text = _THINK_BLOCK_RE.sub("", text or "")
    if "</think>" in text:  # opening tag was consumed by the template: keep what follows
        text = text.rsplit("</think>", 1)[1]
    if "<think>" in text:  # never closed: everything after it is unfinished reasoning
        text = text.split("<think>", 1)[0]
    return text.strip()


def build_prompt(record: dict[str, Any], system_prompt: str | None
                 ) -> tuple[list[dict[str, str]], str, str | list[dict[str, str]]]:
    """(messages to send, reference answer, input) for one golden record.

    The final assistant turn is the reference and is removed; the spec's system prompt is
    injected when the record has no system message. `input` is the user text for a single-turn
    record, else the record's whole prior conversation (role-tagged messages, its own system
    message included) so judges and raters see the context the model answered in.
    """
    messages = record.get("messages") or []
    rid = record.get("id", "?")
    if not messages or messages[-1].get("role") != "assistant":
        raise FtmError("BAD_GOLDEN", f"Golden item {rid} does not end with an assistant message",
                       hint="Golden rows must follow the records schema (§8); re-run `ftm data freeze-golden`.")
    prompt = [{"role": m["role"], "content": m.get("content", "")} for m in messages[:-1]]
    if not any(m["role"] == "user" for m in prompt):
        raise FtmError("BAD_GOLDEN", f"Golden item {rid} has no user message",
                       hint="Golden rows must contain at least one user turn (§8).")
    conversation = [dict(m) for m in prompt]  # before the spec's system prompt is injected
    if system_prompt and prompt[0]["role"] != "system":
        prompt.insert(0, {"role": "system", "content": system_prompt})
    reference = strip_think(messages[-1].get("content", ""))
    user_input: str | list[dict[str, str]] = conversation
    if len(conversation) == 1:
        user_input = conversation[0]["content"]
    return prompt, reference, user_input


def generation_options(spec: Any) -> dict[str, Any]:
    """Ollama `options` from spec.generation, filled from defaults (non-thinking sampling)."""
    gen = {**defaults.DEFAULT_GENERATION, **defaults.NON_THINKING_SAMPLING,
           **{k: v for k, v in _as_dict(_sget(spec, "generation", {})).items() if v is not None}}
    return {"temperature": gen["temperature"], "num_predict": gen["max_tokens"],
            "num_ctx": gen["num_ctx"], "seed": defaults.SEED, "top_p": gen["top_p"], "top_k": gen["top_k"]}


def eval_samples(spec: Any, requested: int | None = None) -> int:
    """Answers per golden item: 1 for greedy decoding (every sample would be identical), else
    `requested` or defaults.EVAL_SAMPLES, clamped to 1..EVAL_SAMPLES_MAX."""
    if float(generation_options(spec)["temperature"]) <= 0:
        return 1
    n = defaults.EVAL_SAMPLES if requested is None else int(requested)
    return max(1, min(n, defaults.EVAL_SAMPLES_MAX))


def _classify(exc: BaseException) -> str:
    """'down' | 'timeout' | 'other' for an exception raised by the Ollama client."""
    if isinstance(exc, FtmError):
        code = exc.code.upper()
        if code in ("OLLAMA_DOWN", "OLLAMA_UNREACHABLE", "OLLAMA_NOT_RUNNING"):
            return "down"
        return "timeout" if "TIMEOUT" in code else "other"
    try:
        import httpx
        if isinstance(exc, httpx.TimeoutException):
            return "timeout"
        if isinstance(exc, (httpx.ConnectError, httpx.RemoteProtocolError)):
            return "down"
    except ImportError:  # pragma: no cover - httpx is in both envs
        pass
    if isinstance(exc, TimeoutError):
        return "timeout"
    if isinstance(exc, ConnectionError):
        return "down"
    return "other"


def _ollama_down(model: str, exc: BaseException) -> FtmError:
    return FtmError("OLLAMA_DOWN", f"Ollama is not reachable while evaluating {model}: {exc}",
                    hint=f"Start Ollama (open the Ollama app or run `ollama serve`; it must listen on "
                         f"{defaults.OLLAMA_URL}), then retry the eval.", retryable=True)


def _generate(client: Any, model: str, messages: list[dict[str, str]], options: dict[str, Any],
              timeout: float, retries: int, rid: str) -> tuple[dict[str, Any], str | None, float]:
    """One chat call with timeout retries: (response or {}, error or None, latency_s)."""
    response, error, latency = None, None, 0.0
    for attempt in range(retries + 1):
        t0 = time.monotonic()
        try:
            response = client.chat(model=model, messages=messages, options=options, timeout=timeout)
            latency = time.monotonic() - t0
            break
        except Exception as exc:  # noqa: BLE001 - classified below, others re-raised
            latency = time.monotonic() - t0
            kind = _classify(exc)
            if kind == "down":
                raise _ollama_down(model, exc) from exc
            if kind != "timeout":
                raise
            error = f"timeout after {timeout:.0f}s (attempt {attempt + 1}/{retries + 1})"
            log(f"eval {rid}: {error}")
    return response or {}, (None if response else error), latency


def evaluate_items(spec: Any, items: list[dict[str, Any]], model: str, client: Any,
                   progress: Progress | None = None, timeout: float = defaults.EVAL_ITEM_TIMEOUT_S,
                   retries: int = defaults.EVAL_TIMEOUT_RETRIES, samples: int = 1) -> list[dict[str, Any]]:
    """Generate + grade every golden item. Returns outputs.jsonl rows (§7, plus extras).

    With `samples` > 1 each item is answered again with seeds SEED+1 .. SEED+samples-1. The row's
    `output`/`checks`/`check_pass` stay the first (seed SEED) answer's; the extra answers go to
    `samples`, and `check_pass_frac`, `checks_frac`, `check_score_mean` average over every answer
    (a timed-out answer counts as the empty output it is). Timing fields describe the first answer.
    """
    resolved_checks(spec)  # fail fast on a bad checks: list before spending GPU time
    options = generation_options(spec)
    samples = max(1, int(samples))
    system_prompt = _sget(spec, "system_prompt", "") or None
    rows: list[dict[str, Any]] = []
    total = len(items)
    for i, record in enumerate(items, 1):
        messages, reference, user_input = build_prompt(record, system_prompt)
        rid = record.get("id", f"item-{i}")
        if progress:
            progress(i - 1, total, f"generating {i}/{total} ({rid})")
        response, error, latency = _generate(client, model, messages, options, timeout, retries, rid)
        output = strip_think(response.get("content", ""))
        graded = run_checks(spec, output, reference)
        row = {"id": rid, "source": record.get("source", "unknown"),
               "golden_set": record.get("golden_set", "core"), "input": user_input,
               "reference": reference, "output": output, "checks": graded["checks"],
               "check_pass": graded["check_pass"], "check_score": graded["check_score"],
               "check_details": graded["details"], "latency_s": round(latency, 3),
               "tokens_per_sec": _num(response.get("tokens_per_sec")),
               "eval_count": int(response.get("eval_count") or 0)}
        if not response:
            row["error"] = error
        if samples > 1:
            # A timed-out answer grades as the empty output it is (a fail), as with one sample.
            answered = [graded]
            extra: list[dict[str, Any]] = []
            for k in range(1, samples):
                if progress:
                    progress(i - 1, total, f"generating {i}/{total} ({rid}), sample {k + 1}/{samples}")
                opts = {**options, "seed": int(options["seed"]) + k}
                resp_k, err_k, _ = _generate(client, model, messages, opts, timeout, retries, rid)
                out_k = strip_think(resp_k.get("content", ""))
                g = run_checks(spec, out_k, reference)
                extra.append({"seed": opts["seed"], "output": out_k, "checks": g["checks"],
                              "check_pass": g["check_pass"], "check_score": g["check_score"],
                              "check_details": g["details"], **({"error": err_k} if not resp_k else {})})
                answered.append(g)
            row["samples"] = extra
            row["n_samples"] = len(answered)
            row["check_pass_frac"] = _rate([g["check_pass"] for g in answered])
            row["checks_frac"] = {name: _rate([bool(g["checks"].get(name)) for g in answered])
                                  for name in graded["checks"]}
            row["check_score_mean"] = _mean([g["check_score"] for g in answered])
        rows.append(row)
        if progress:
            status = "error" if "error" in row else "pass" if row["check_pass"] else "fail"
            if "check_pass_frac" in row:
                status += f", {row['check_pass_frac']:.2f} of {row['n_samples']} answers pass"
                timeouts = sum(1 for x in row["samples"] if "error" in x)
                if timeouts:
                    status += f", {timeouts} extra answer(s) timed out"
            progress(i, total, f"graded {i}/{total} ({rid}): {status}")
    if rows and all("error" in r for r in rows):
        raise FtmError("EVAL_TIMEOUT", f"Every golden item timed out on {model}",
                       hint="The model is too slow or the GPU is busy: check `ollama ps`, close other GPU "
                            "apps, or export a smaller quant; then retry the eval.", retryable=True)
    extra = [x for r in rows for x in (r.get("samples") or [])]
    timed_out = sum(1 for x in extra if "error" in x)
    if extra and timed_out / len(extra) >= defaults.EVAL_SAMPLE_TIMEOUT_MAX_SHARE:
        # Timed-out answers grade as fails: this many would make the check rates measure the GPU.
        raise FtmError("EVAL_TIMEOUT", f"{timed_out} of {len(extra)} extra sampled answers timed out on {model}",
                       hint="The GPU was likely busy during the eval: check `ollama ps`, close other GPU apps, "
                            "then retry the eval (or `ftm eval --samples 1`).", retryable=True)
    return rows


def _num(v: Any) -> float | None:
    return round(float(v), 2) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _rate(values: list[bool]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


def _mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


def aggregate_tokens_per_sec(rows: list[dict[str, Any]]) -> float | None:
    """Token-weighted decode speed: Σ tokens / Σ (tokens / tps); plain mean if counts missing."""
    timed = [(r["eval_count"], r["tokens_per_sec"]) for r in rows
             if r.get("tokens_per_sec") and r.get("eval_count")]
    if timed:
        return round(sum(c for c, _ in timed) / sum(c / t for c, t in timed), 2)
    speeds = [r["tokens_per_sec"] for r in rows if r.get("tokens_per_sec")]
    return round(sum(speeds) / len(speeds), 2) if speeds else None


def row_check_pass(row: dict[str, Any]) -> float:
    """An outputs.jsonl row's check pass as a number: the pass fraction over its answers when it
    was sampled more than once, else 1.0 / 0.0."""
    frac = row.get("check_pass_frac")
    return float(frac) if isinstance(frac, (int, float)) else (1.0 if row.get("check_pass") else 0.0)


def row_check(row: dict[str, Any], name: str) -> float:
    """One check's pass for a row, as `row_check_pass` does for all checks."""
    frac = (row.get("checks_frac") or {}).get(name)
    return float(frac) if isinstance(frac, (int, float)) else (1.0 if (row.get("checks") or {}).get(name) else 0.0)


def _row_check_score(row: dict[str, Any]) -> float:
    m = row.get("check_score_mean")
    return float(m) if isinstance(m, (int, float)) else float(row.get("check_score") or 0.0)


def summarize(rows: list[dict[str, Any]], check_names: list[str]) -> dict[str, Any]:
    """eval/summary.json (§7): n, check_pass_rate, mean_check_score, tokens_per_sec, by_check, ...

    Rates average each item's pass fraction over its answers (`eval_samples` per item)."""
    by_source: dict[str, dict[str, Any]] = {}
    for source in sorted({r["source"] for r in rows}):
        sub = [r for r in rows if r["source"] == source]
        by_source[source] = {"n": len(sub), "check_pass_rate": _mean([row_check_pass(r) for r in sub]),
                             "mean_check_score": _mean([_row_check_score(r) for r in sub])}
    return {
        "n": len(rows),
        "eval_samples": max((int(r.get("n_samples") or 1) for r in rows), default=1),
        "check_pass_rate": _mean([row_check_pass(r) for r in rows]),
        "mean_check_score": _mean([_row_check_score(r) for r in rows]),
        "tokens_per_sec": aggregate_tokens_per_sec(rows),
        "by_check": {name: _mean([row_check(r, name) for r in rows]) for name in check_names},
        "by_source": by_source,
        "mean_latency_s": _mean([r["latency_s"] for r in rows]),
        "errors": sum(1 for r in rows if "error" in r),
        # extra sampled answers that timed out: graded as fails, so they lower the rates above
        "sample_errors": sum(1 for r in rows for x in (r.get("samples") or []) if "error" in x),
    }


def summarize_by_golden_set(rows: list[dict[str, Any]], check_names: list[str]) -> dict[str, Any] | None:
    """{set: {n, check_pass_rate, mean_check_score, by_check, by_source}} when the eval covered more
    than one golden set (core + extensions), else None."""
    sets = list(dict.fromkeys(r.get("golden_set", "core") for r in rows))
    if len(sets) < 2:
        return None
    keys = ("n", "check_pass_rate", "mean_check_score", "by_check", "by_source")
    out = {}
    for name in sets:
        full = summarize([r for r in rows if r.get("golden_set", "core") == name], check_names)
        out[name] = {k: full[k] for k in keys}
    return out


def _versions_tag(versions: dict[str, Any]) -> str:
    """Short name of an exam version: the core sha alone, or a hash over every set's sha."""
    if set(versions) == {"core"}:
        return str(versions.get("core") or "unknown")[:8]
    return sha256_text(json.dumps(versions, sort_keys=True))[:8]


def _free_sibling(base: Path) -> Path:
    dest, n = base, 1
    while dest.exists():
        n += 1
        dest = base.with_name(f"{base.name}-{n}")
    return dest


def eval_backup_path(pp: ProjectPaths, round: int) -> Path | None:
    """Where rounds/rNNN/eval goes before a re-eval: eval.prev-<exam sha>-<UTC stamp>; None if there is none."""
    from .data import eval_golden_versions
    eval_dir = pp.round_dir(round) / "eval"
    if not eval_dir.exists():
        return None
    old = read_json(eval_dir / "summary.json", default={}) or {}
    return _free_sibling(pp.round_dir(round) / f"eval.prev-{_versions_tag(eval_golden_versions(pp, round, old))}-{stamp()}")


def swap_in_eval(pp: ProjectPaths, round: int, new_dir: Path, backup: Path | None) -> None:
    """Move the old eval dir to `backup` (never deleted), then `new_dir` to eval. A locked file (Windows)
    raises a retryable EVAL_BACKUP_FAILED and leaves the new results in `new_dir`."""
    eval_dir = pp.round_dir(round) / "eval"
    keep = (f"The new results are kept in {new_dir}; to use them without re-running, move {eval_dir} aside "
            f"and rename {new_dir.name} to eval.")
    if backup is not None:
        try:
            eval_dir.rename(backup)
        except OSError as e:
            raise FtmError("EVAL_BACKUP_FAILED", f"Could not move {eval_dir} to {backup.name}: {e}",
                           hint=f"Close any program holding files under {eval_dir} and retry. {keep}",
                           retryable=True) from e
    try:
        new_dir.rename(eval_dir)
    except OSError as e:
        if backup is not None:
            try:
                backup.rename(eval_dir)  # put the old results back where they were
            except OSError:
                pass
        raise FtmError("EVAL_BACKUP_FAILED", f"Could not move {new_dir.name} to {eval_dir}: {e}",
                       hint=f"Close any program holding files under {pp.round_dir(round)} and retry. {keep}",
                       retryable=True) from e


# ---- I/O ---------------------------------------------------------------------------------
def _progress_fn(ctx: Any) -> Progress | None:
    fn = getattr(ctx, "progress", None) if ctx is not None else None
    if callable(fn):
        return lambda step, total, message: fn(step=step, total=total, message=message)
    return ctx if callable(ctx) else None


def exported_model(pp: ProjectPaths, round: int) -> str:
    export = read_json(pp.round_dir(round) / "export.json")
    model = (export or {}).get("ollama_model")
    if not model:
        raise FtmError("NOT_EXPORTED", f"Round {round} has no exported Ollama model "
                                       f"({pp.round_dir(round) / 'export.json'} missing or incomplete)",
                       hint=f"Eval runs in state `exported`, so rebuild the round's export with "
                            f"`ftm export --reexport --round {round}` (plain `ftm export` needs state `trained`).",
                       next_actions=[f"ftm export --reexport --round {round}"])
    return str(model)


def _default_client() -> Any:
    from .ollama import OllamaClient
    return OllamaClient()


def run(ctx: Any, paths: Paths, pp: ProjectPaths, round: int, args: dict[str, Any] | None,
        client: Any = None) -> dict[str, Any]:
    """Evaluate round `round`; writes eval/outputs.jsonl + eval/summary.json and returns the summary."""
    from .data import golden_versions, load_golden
    from .spec import load_spec

    args = args or {}
    model = exported_model(pp, round)
    spec = load_spec(pp.spec)
    items = list(load_golden(pp))
    if not items:
        raise FtmError("NO_GOLDEN", "The golden set is empty or not frozen",
                       hint="Add data and run `ftm data freeze-golden` before evaluating.",
                       next_actions=["ftm data freeze-golden"])
    if args.get("limit"):
        items = items[: int(args["limit"])]
    client = client or _default_client()
    started = now_iso()
    rows = evaluate_items(spec, items, model, client, progress=_progress_fn(ctx),
                          timeout=float(args.get("timeout") or defaults.EVAL_ITEM_TIMEOUT_S),
                          samples=eval_samples(spec, args.get("samples")))
    names = [name for name, _ in resolved_checks(spec)]
    summary = {"round": round, "model": model, **summarize(rows, names),
               "golden_versions": golden_versions(pp), "started": started, "ended": now_iso()}
    by_set = summarize_by_golden_set(rows, names)
    if by_set:
        summary["by_golden_set"] = by_set
    eval_dir: Path = pp.round_dir(round) / "eval"
    if args.get("champion_reeval"):
        # `ftm eval --champion`: write aside first, then keep the old results next to the new ones
        backup = eval_backup_path(pp, round)
        if backup:
            summary["previous_eval"] = str(backup)
        new_dir = _free_sibling(pp.round_dir(round) / f"eval.new-{stamp()}")
        write_jsonl(new_dir / "outputs.jsonl", rows)
        write_json(new_dir / "summary.json", summary)
        swap_in_eval(pp, round, new_dir, backup)
    else:
        write_jsonl(eval_dir / "outputs.jsonl", rows)
        write_json(eval_dir / "summary.json", summary)
    log(f"eval {round_name(round)} {model}: pass {summary['check_pass_rate']:.2f}, "
        f"score {summary['mean_check_score']:.2f}, {summary['tokens_per_sec']} tok/s")
    return {**summary, "artifacts": [str(eval_dir / "outputs.jsonl"), str(eval_dir / "summary.json")]}
