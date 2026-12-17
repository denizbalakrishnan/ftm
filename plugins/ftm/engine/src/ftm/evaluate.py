"""Evaluate an exported round on the frozen golden set through Ollama (ARCHITECTURE §7).

`run(ctx, paths, pp, round, args, client=None)` is called by the eval worker. It generates one
answer per golden item with the round's Ollama model (same model + template that is served),
grades it with `ftm.graders.run_checks` and writes `rounds/rNNN/eval/outputs.jsonl` and
`eval/summary.json`. It never touches project state (the worker does, §5).

The pure core (`build_prompt`, `strip_think`, `generation_options`, `evaluate_items`,
`summarize`) is separated from loading/writing so it can be tested with a fake client.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any, Callable

from . import defaults
from .graders import _as_dict, _sget, resolved_checks, run_checks
from .paths import Paths, ProjectPaths, round_name
from .util import FtmError, log, now_iso, read_json, write_json, write_jsonl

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


def evaluate_items(spec: Any, items: list[dict[str, Any]], model: str, client: Any,
                   progress: Progress | None = None, timeout: float = defaults.EVAL_ITEM_TIMEOUT_S,
                   retries: int = defaults.EVAL_TIMEOUT_RETRIES) -> list[dict[str, Any]]:
    """Generate + grade every golden item. Returns outputs.jsonl rows (§7, plus extras)."""
    resolved_checks(spec)  # fail fast on a bad checks: list before spending GPU time
    options = generation_options(spec)
    system_prompt = _sget(spec, "system_prompt", "") or None
    rows: list[dict[str, Any]] = []
    total = len(items)
    for i, record in enumerate(items, 1):
        messages, reference, user_input = build_prompt(record, system_prompt)
        rid = record.get("id", f"item-{i}")
        if progress:
            progress(i - 1, total, f"generating {i}/{total} ({rid})")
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
        response = response or {}
        output = strip_think(response.get("content", ""))
        graded = run_checks(spec, output, reference)
        row = {"id": rid, "source": record.get("source", "unknown"), "input": user_input,
               "reference": reference, "output": output, "checks": graded["checks"],
               "check_pass": graded["check_pass"], "check_score": graded["check_score"],
               "check_details": graded["details"], "latency_s": round(latency, 3),
               "tokens_per_sec": _num(response.get("tokens_per_sec")),
               "eval_count": int(response.get("eval_count") or 0)}
        if not response:
            row["error"] = error
        rows.append(row)
        if progress:
            status = "error" if "error" in row else "pass" if row["check_pass"] else "fail"
            progress(i, total, f"graded {i}/{total} ({rid}): {status}")
    if rows and all("error" in r for r in rows):
        raise FtmError("EVAL_TIMEOUT", f"Every golden item timed out on {model}",
                       hint="The model is too slow or the GPU is busy: check `ollama ps`, close other GPU "
                            "apps, or export a smaller quant; then retry the eval.", retryable=True)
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


def summarize(rows: list[dict[str, Any]], check_names: list[str]) -> dict[str, Any]:
    """eval/summary.json (§7): n, check_pass_rate, mean_check_score, tokens_per_sec, by_check, ..."""
    by_source: dict[str, dict[str, Any]] = {}
    for source in sorted({r["source"] for r in rows}):
        sub = [r for r in rows if r["source"] == source]
        by_source[source] = {"n": len(sub), "check_pass_rate": _rate([r["check_pass"] for r in sub]),
                             "mean_check_score": _mean([r["check_score"] for r in sub])}
    return {
        "n": len(rows),
        "check_pass_rate": _rate([r["check_pass"] for r in rows]),
        "mean_check_score": _mean([r["check_score"] for r in rows]),
        "tokens_per_sec": aggregate_tokens_per_sec(rows),
        "by_check": {name: _rate([r["checks"].get(name, False) for r in rows]) for name in check_names},
        "by_source": by_source,
        "mean_latency_s": _mean([r["latency_s"] for r in rows]),
        "errors": sum(1 for r in rows if "error" in r),
    }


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
    from .data import load_golden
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
                          timeout=float(args.get("timeout") or defaults.EVAL_ITEM_TIMEOUT_S))
    names = [name for name, _ in resolved_checks(spec)]
    summary = {"round": round, "model": model, **summarize(rows, names),
               "started": started, "ended": now_iso()}
    eval_dir: Path = pp.round_dir(round) / "eval"
    write_jsonl(eval_dir / "outputs.jsonl", rows)
    write_json(eval_dir / "summary.json", summary)
    log(f"eval {round_name(round)} {model}: pass {summary['check_pass_rate']:.2f}, "
        f"score {summary['mean_check_score']:.2f}, {summary['tokens_per_sec']} tok/s")
    return {**summary, "artifacts": [str(eval_dir / "outputs.jsonl"), str(eval_dir / "summary.json")]}
