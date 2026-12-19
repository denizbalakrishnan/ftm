"""Close a round: metrics, accept/reject, champion promotion, pruning, ledger, feedback.md (§11, §12).

`decide(paths, pp, project, spec, round, ollama_client=None)` mutates `project` (champion,
rejection counter, state `decided` or `paused`) and saves it. Order is chosen so a crash or an
Ollama error can be retried safely: metrics.json first, then Ollama (promotion errors abort
before any state is touched), then registry, project fields, decision.json, feedback.md, the
ledger entry, and finally project.json.

The Ollama client is injected (tests use a fake). It needs `copy(source, destination)` and
`delete(model)`; `delete` may return False or raise a not-found error for a missing model, both
are tolerated. By default `ftm.ollama.OllamaClient` is used when it offers those two methods,
else a tiny httpx fallback (`/api/copy`, `/api/delete`).

Pruning: on accept, the Ollama models (and any *.gguf / merged/ leftovers in the round dirs) of
every earlier round except the previous champion are removed; on reject, the rejected
candidate's model is removed right away (it can never become champion; keeping it only costs
1-2 GB of disk per round).
"""

from __future__ import annotations

import math
import re
import shutil
from pathlib import Path
from typing import Any, Protocol

from . import defaults
from .judging import read_key_items, render_input, unblinded_judgments
from .paths import Paths, ProjectPaths, round_name
from .project import Project, ledger_append, registry_update
from .scoring import (
    accept_rule,
    compute_metrics,
    item_scores,
    key_metrics,
    load_round_inputs,
    min_tokens_per_sec,
    check_noise,
    read_metrics,
    rubric_axes,
    spec_get,
)
from .util import FtmError, atomic_write_text, now_iso, parse_iso, read_json, read_jsonl, write_json


class OllamaOps(Protocol):
    def copy(self, source: str, destination: str) -> Any: ...

    def delete(self, model: str) -> Any: ...


class _HttpOllama:
    """Fallback client: just the two calls decide needs."""

    def __init__(self, url: str = defaults.OLLAMA_URL, timeout: float = 60.0):
        self.url, self.timeout = url.rstrip("/"), timeout

    def _request(self, method: str, path: str, body: dict[str, Any]) -> Any:
        import httpx
        try:
            return httpx.request(method, self.url + path, json=body, timeout=self.timeout)
        except httpx.HTTPError as e:
            raise FtmError("OLLAMA_DOWN", f"Cannot reach Ollama at {self.url} ({e.__class__.__name__}).",
                           hint="Start Ollama (open the app or run `ollama serve`) and run `ftm decide` again.",
                           retryable=True) from e

    def copy(self, source: str, destination: str) -> None:
        r = self._request("POST", "/api/copy", {"source": source, "destination": destination})
        if r.status_code == 404:
            raise FtmError("MODEL_MISSING", f"Ollama has no model {source}.",
                           hint="The round's model was removed after its export: rebuild it with "
                                "`ftm export --reexport --round N` (keeps the round's results), then `ftm decide`.",
                           retryable=True)
        if r.status_code >= 400:
            raise FtmError("OLLAMA_ERROR", f"ollama copy {source} -> {destination} failed: HTTP {r.status_code}",
                           hint="Check `ollama list` and the Ollama log, then retry.", retryable=True)

    def delete(self, model: str) -> bool:
        r = self._request("DELETE", "/api/delete", {"model": model})
        if r.status_code == 404:
            return False
        if r.status_code >= 400:
            raise FtmError("OLLAMA_ERROR", f"ollama rm {model} failed: HTTP {r.status_code}",
                           hint="Remove it manually with `ollama rm`.", retryable=True)
        return True


def default_client() -> OllamaOps:
    try:
        from .ollama import OllamaClient  # type: ignore[attr-defined]
        client = OllamaClient()
    except Exception:  # noqa: BLE001 - module missing or a different API: use the fallback
        return _HttpOllama()
    if callable(getattr(client, "copy", None)) and callable(getattr(client, "delete", None)):
        return client
    return _HttpOllama()


# ---- small pure helpers ---------------------------------------------------------------------


def _is_missing(exc: BaseException) -> bool:
    text = f"{getattr(exc, 'code', '')} {exc}".lower()
    return any(s in text for s in ("not found", "not_found", "missing", "404", "no model"))


def free_gb(path: Path) -> float:
    p = Path(path)
    while not p.exists() and p.parent != p:
        p = p.parent
    return shutil.disk_usage(p).free / 1024**3


def _num(v: Any) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _pct(v: Any) -> str:
    return "n/a" if v is None else f"{100 * v:.0f}%"


def _f(v: Any, nd: int = 3) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, bool):
        return "yes" if v else "no"
    return f"{v:.{nd}f}" if isinstance(v, float) else str(v)


_WORD_RE = re.compile(r"\w+", re.UNICODE)


def shell_safe(text: str) -> str:
    """Text safe inside a double-quoted shell argument in bash, zsh and PowerShell: no backticks
    (command substitution / escape), no `$` (expansion), no embedded double quotes."""
    return str(text).replace("`", "'").replace('"', "'").replace("$", "")


def forbidden_ngrams(texts: list[str], n: int = defaults.NGRAM) -> set[tuple[str, ...]]:
    """Word n-grams of golden inputs; short inputs (3..n-1 words) contribute themselves whole."""
    grams: set[tuple[str, ...]] = set()
    for t in texts:
        words = [w.lower() for w in _WORD_RE.findall(t or "")]
        if 3 <= len(words) < n:
            grams.add(tuple(words))
        grams.update(tuple(words[i:i + n]) for i in range(len(words) - n + 1))
    return grams


def safe_snippet(text: Any, forbidden: set[tuple[str, ...]], limit: int = defaults.FEEDBACK_SNIPPET_CHARS) -> str:
    """One-line, truncated text with every run of words copied from a golden input replaced by [...].

    Guarantees feedback.md never carries verbatim golden inputs, even when a model output or a
    judge's evidence quotes them.
    """
    s = "" if text is None else str(text)
    toks = list(_WORD_RE.finditer(s))
    words = [m.group(0).lower() for m in toks]
    marked = [False] * len(toks)
    sizes = sorted({len(g) for g in forbidden}, reverse=True)
    for n in sizes:
        for i in range(len(words) - n + 1):
            if tuple(words[i:i + n]) in forbidden:
                for j in range(i, i + n):
                    marked[j] = True
    out, pos, i = [], 0, 0
    while i < len(toks):
        if not marked[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(toks) and marked[j + 1]:
            j += 1
        out.append(s[pos:toks[i].start()])
        out.append("[...]")
        pos = toks[j].end()
        i = j + 1
    out.append(s[pos:])
    flat = " ".join("".join(out).split()).replace("|", "/")
    return flat if len(flat) <= limit else flat[: limit - 1].rstrip() + "…"


# ---- suggestion -----------------------------------------------------------------------------


def _passes(t: dict[str, Any], epochs: int) -> float:
    """How many passes over the data the run made: `epochs`, unless `max_steps` capped it (then HF ignores
    num_train_epochs and the passes are steps / steps-per-epoch)."""
    max_steps, steps, rows = _num(t.get("max_steps")), _num(t.get("steps")), _num(t.get("rows"))
    eff = (_num(t.get("batch_size")) or 1) * (_num(t.get("grad_accum")) or 1)
    if max_steps and max_steps > 0 and steps and rows and eff:
        return steps / math.ceil(rows / eff)
    return float(epochs)


def _loss_signals(curve: Any, epochs: float = 1) -> dict[str, Any]:
    pts = [(float(s), float(l)) for s, l in (curve or []) if isinstance(l, (int, float))] if isinstance(curve, list) else []
    if len(pts) < 4:
        return {"underfit": False, "unstable": False}
    # Per-step losses of one 16-row batch are noisy (+-30% step to step), so compare window MEANS:
    # the last quarter against the quarter before it. Single points made a flat curve whose last
    # step happened to dip read as "still falling 35%".
    losses = [l for _, l in pts]
    q = max(1, len(losses) // 4)
    tail, prev = losses[-q:], losses[-2 * q:-q]
    tail_mean, prev_mean = sum(tail) / len(tail), sum(prev) / len(prev)
    drop = (prev_mean - tail_mean) / prev_mean if prev_mean > 0 else 0.0
    # unstable: ended above the start, or the last quarter sits 25% above the best stretch before it
    # (a spike that settled on a higher plateau anywhere in the run, not only in the last quarter)
    head = losses[:-q]
    best_before = min(sum(head[i:i + q]) / q for i in range(len(head) - q + 1))
    unstable = tail_mean > losses[0] or (best_before > 0 and tail_mean > 1.25 * best_before)
    # In a run of 2+ epochs the last quarter lies after epoch 1: the model re-sees rows it already trained on, at
    # the lowest learning rate, so the train loss falls there whatever the training state, and by how much depends
    # on which batches the seeded shuffle puts last (rounds on the same pool and seed repeat the same per-step
    # losses). Without a held-out loss that drop says nothing about under-training: feedback.md reports it, the
    # suggestion does not act on it. A tail already below the overfit threshold is not under-trained either (the
    # two rules must not disagree). `epochs` is the number of passes the run made (see _passes).
    replay = epochs > 1
    underfit = (not replay and drop >= defaults.SUGGEST_UNDERFIT_DROP
                and tail_mean >= defaults.SUGGEST_OVERFIT_LOSS)
    return {"underfit": underfit, "unstable": unstable, "tail_drop": round(drop, 3),
            "tail_mean": round(tail_mean, 5), "replay_drop": replay and drop >= defaults.SUGGEST_UNDERFIT_DROP}


_COUNTS_RE = re.compile(r"\((\d+) values vs (\d+) in reference\)")
# failure shape -> (what the outputs do wrong, which rows teach the fix); paths differ per task, so the wording
# speaks of entries/values, not of a particular field
SHAPE_ADVICE = {
    "extra": ("list more entries than the reference: they invent or over-extract",
              "rows whose inputs mix entries that belong in the answer with look-alikes that do not (ideas, "
              "tentative, declined or already-done items, names of tools or projects), with answers that list only "
              "the real ones"),
    "missing": ("list fewer entries than the reference: they miss some",
                "rows with many entries, including short, buried or indirectly phrased ones, with answers that list "
                "all of them"),
    "wrong": ("have as many entries as the reference but wrong values",
              "rows where the right value is hard to read (indirect phrasing, nicknames, first person, several "
              "candidates), with answers that pick it correctly"),
}


def failure_shapes(outputs: Any) -> dict[str, dict[str, int]]:
    """Per failed check whose reason carries value counts (field_match): how many failures list more values than
    the reference ("extra"), fewer ("missing"), or as many but different ones ("wrong")."""
    shapes: dict[str, dict[str, int]] = {}
    for o in outputs or []:
        if not isinstance(o, dict):
            continue
        details = o.get("check_details") or {}
        for name, ok in (o.get("checks") or {}).items():
            m = None if ok else _COUNTS_RE.search(str(details.get(name) or ""))
            if m:
                got, want = int(m.group(1)), int(m.group(2))
                kind = "extra" if got > want else "missing" if got < want else "wrong"
                shapes.setdefault(name, {"extra": 0, "missing": 0, "wrong": 0})[kind] += 1
    return shapes


def dominant_shape(counts: dict[str, int] | None) -> tuple[str, int, int] | None:
    """(shape, its count, all classified failures) when one shape is at least half of them, else None."""
    total = sum((counts or {}).values())
    if not total:
        return None
    kind, n = max(counts.items(), key=lambda kv: (kv[1], kv[0]))
    return (kind, n, total) if 2 * n >= total else None


def suggest_next_change(metrics: dict[str, Any], champion_metrics: dict[str, Any] | None,
                        telemetry: dict[str, Any] | None, plan_history: list[dict[str, Any]],
                        data_stats: dict[str, Any], check_shapes: dict[str, dict[str, int]] | None = None,
                        ) -> dict[str, Any]:
    """Exactly ONE primary change for the next round, by deterministic rules (first match wins).

    Inputs: this round's metrics; the champion's metrics before this decision (None for the
    first model); telemetry.json of this round plus `telemetry["train_config"]` (the resolved
    TrainConfig dict, may be absent); plan_history = [{"round", "hypothesis", "changes",
    "accepted"}] oldest first; data_stats = {"pool": {"real", "synthetic", "feedback"}, "pool_total",
    "usage_corrections"}.

    Rules, in priority order (a hyper-parameter rule is skipped when exactly the same `changes`
    were already tried in a rejected round; the targeted_data rules are skipped right after a rejected
    data round (empty `changes`), whose rows `ftm data build` now leaves out, so the next round tries
    a training change on the champion's data instead of the same kind of data again):
      1. add_data          pool_total < MIN_TRAIN_ROWS: add real rows, then matching synthetic.
      2. hardware_down     training hit MAX_OOM_RETRIES OOMs: halve batch (or seq_len), double accum.
      3. add_feedback_rows MCP usage corrections exist since the last round: train on them.
      4. add_real_data     synthetic golden items score > real ones by > SYNTH_REAL_GAP_WARN:
                           synthetic data is off-distribution; add real / real-like rows.
      5. first_finetune    round 0 (no telemetry): train with defaults; data emphasis = worst check.
      6. targeted_data     worst check fails on >= SUGGEST_CHECK_FAIL_RATE of items; with value counts in
                           its reasons (field_match) the data targets the dominant failure shape
                           (targeted_data:check:<name>:extra|missing|wrong).
      7. epochs-1          worse than the champion and final loss < SUGGEST_OVERFIT_LOSS (overfit).
      8. lr*0.5            loss curve rose at the end / diverged.
      9. epochs+1          a 1-epoch run whose loss still fell >= SUGGEST_UNDERFIT_DROP over the last quarter
                           and is not below SUGGEST_OVERFIT_LOSS (after epoch 1 the train loss falls on re-seen
                           rows, so a multi-epoch tail drop is reported as replay_drop, not acted on).
     10. targeted_data     weakest rubric axis mean < SUGGEST_WEAK_RUBRIC.
     11. rank_up           two rejections in a row and VRAM headroom (< VRAM_STEP_UP_BELOW): r x2.
     12. targeted_data     fallback: more rows like the lowest-scoring items.
    Returns {"change", "changes" (ftm plan --change k=v overrides, may be empty), "hypothesis",
    "rationale"}.
    """
    t = telemetry or {}
    cfg = t.get("train_config") or {}
    pool = data_stats.get("pool_total", 0) or 0
    tried_rejected = [p.get("changes") or {} for p in plan_history if p.get("accepted") is False]
    last = plan_history[-1] if plan_history else {}
    data_just_rejected = last.get("accepted") is False and not (last.get("changes") or {}) and last.get("round", 0) > 0
    score = metrics.get("score")
    score_s = _f(score)

    def out(change: str, changes: dict[str, Any], hypothesis: str, rationale: str) -> dict[str, Any] | None:
        if changes and changes in tried_rejected:
            return None
        if data_just_rejected and change.startswith("targeted_data"):
            return None
        return {"change": change, "changes": changes, "hypothesis": shell_safe(hypothesis), "rationale": rationale}

    def pick() -> dict[str, Any] | None:
        if pool < defaults.MIN_TRAIN_ROWS:
            return out("add_data", {}, f"Growing the training pool from {pool} to at least "
                       f"{defaults.RECOMMENDED_TRAIN_ROWS} rows raises the score above {score_s}.",
                       f"Only {pool} trainable rows (minimum {defaults.MIN_TRAIN_ROWS}); every other change is "
                       "noise until there is enough data. Add real rows first, then synthetic rows that mirror them.")
        if (t.get("oom_retries") or 0) >= defaults.MAX_OOM_RETRIES:
            b, ga, seq = int(cfg.get("batch_size") or t.get("batch_size") or 1), \
                int(cfg.get("grad_accum") or t.get("grad_accum") or 1), int(cfg.get("seq_len") or t.get("seq_len") or 1024)
            changes = ({"batch_size": b // 2, "grad_accum": ga * 2} if b > 1
                       else {"seq_len": max(defaults.MIN_SEQ_LEN, seq // 2), "grad_accum": ga * 2})
            r = out("hardware_down", changes, "Training without OOM retries (smaller micro-batch) gives a "
                    "stable run whose score is at least the champion's.",
                    f"Training needed {t.get('oom_retries')} OOM retries, so it ran degraded; shrink the micro-batch "
                    "deliberately instead.")
            if r:
                return r
        if (data_stats.get("usage_corrections") or 0) > 0:
            n = data_stats["usage_corrections"]
            return out("add_feedback_rows", {}, f"Training on the {n} user correction(s) from real usage raises "
                       f"quality on the user's own inputs (score above {score_s}).",
                       f"{n} correction(s) were given through rate_output since the last round; they are the most "
                       "direct signal of what the user wants and become source=feedback rows at `ftm data build`.")
        src = metrics.get("by_source") or {}
        real_q = (src.get("real") or {}).get("score")
        syn_q = (src.get("synthetic") or {}).get("score")
        if real_q is not None and syn_q is not None and syn_q - real_q > defaults.SYNTH_REAL_GAP_WARN:
            return out("add_real_data", {}, f"Adding real (or closely real-like) rows closes the real-vs-synthetic "
                       f"gap: real score rises from {_f(real_q)} toward {_f(syn_q)}.",
                       f"Synthetic items score {_f(syn_q)} but real ones {_f(real_q)} (gap > "
                       f"{defaults.SYNTH_REAL_GAP_WARN}): the synthetic data is off-distribution.")
        # after a rejection the next round builds on the champion (its data and config), so its weaknesses are the
        # target, not the rejected model's own regressions
        on_champion = last.get("accepted") is False and bool((champion_metrics or {}).get("by_check"))
        by_check = (champion_metrics if on_champion else metrics).get("by_check") or {}
        worst = min(by_check.items(), key=lambda kv: (kv[1] if kv[1] is not None else 1.0, kv[0]), default=None)
        worst_fails = worst is not None and worst[1] is not None and 1 - worst[1] >= defaults.SUGGEST_CHECK_FAIL_RATE
        if not t and champion_metrics is None:
            focus = f" Emphasise rows that satisfy `{worst[0]}` (pass rate {_pct(worst[1])})." if worst_fails else ""
            return out("first_finetune", {}, f"Fine-tuning on the current {pool}-row pool with default settings "
                       f"beats the untuned base (score {score_s}).",
                       "This was the baseline round; the first change is training itself." + focus)
        if worst_fails:
            n_rows = max(20, pool // 10)
            target = f"{_pct(worst[1])} to at least {_pct(min(1.0, (worst[1] or 0) + 0.15))}"
            shape = dominant_shape((check_shapes or {}).get(worst[0]))
            if shape:  # say HOW it fails, so the data targets the cause (and differs from other shapes' data)
                kind, n, total = shape
                does, rows = SHAPE_ADVICE[kind]
                whose = "the champion's " if on_champion else ""
                r = out(f"targeted_data:check:{worst[0]}:{kind}", {},
                        f"Adding ~{n_rows} {rows} raises the {worst[0]} pass rate from {target}.",
                        f"`{worst[0]}` is {whose}most-failed check ({_pct(1 - worst[1])} of eval answers fail); {n} of "
                        f"{total} of its failures {does}.")
            else:
                r = out(f"targeted_data:check:{worst[0]}", {},
                        f"Adding ~{n_rows} rows whose answers satisfy the {worst[0]} check raises its pass rate from "
                        f"{target}.",
                        f"`{worst[0]}` is {'the champion' + chr(39) + 's ' if on_champion else ''}most-failed check "
                        f"({_pct(1 - worst[1])} of eval answers fail).")
            if r:
                return r
        epochs = int(cfg.get("epochs") or t.get("epochs") or defaults.EPOCHS)
        lr = float(cfg.get("learning_rate") or t.get("learning_rate") or defaults.LEARNING_RATE)
        signals = _loss_signals(t.get("loss_curve"), _passes(t, epochs))
        # with max_steps set, HF ignores num_train_epochs, so an epochs change would be a no-op round
        epochs_matter = not ((_num(t.get("max_steps")) or 0) > 0 or (_num(cfg.get("max_steps")) or 0) > 0)
        # the last quarter's mean loss when there is a curve; the last step alone is batch noise
        final_loss = _num(signals.get("tail_mean")) if signals.get("tail_mean") is not None else _num(t.get("final_loss"))
        champ_score = (champion_metrics or {}).get("score")
        if (champ_score is not None and score is not None and score < champ_score - defaults.SCORE_MARGIN
                and final_loss is not None and final_loss < defaults.SUGGEST_OVERFIT_LOSS and epochs > 1
                and epochs_matter):
            r = out("epochs-1", {"epochs": epochs - 1}, f"Training {epochs - 1} epoch(s) instead of {epochs} "
                    f"reduces overfitting and lifts the score above the champion's {_f(champ_score)}.",
                    f"Final train loss {_f(final_loss)} is very low while the score fell below the champion's.")
            if r:
                return r
        if signals["unstable"]:
            r = out("lr*0.5", {"learning_rate": lr * 0.5}, f"Halving the learning rate to {lr * 0.5:g} gives a "
                    f"stable loss curve and a score above {score_s}.",
                    "The loss rose at the end of training (or ended above where it started): the step size is too large.")
            if r:
                return r
        if signals["underfit"] and epochs < defaults.SUGGEST_MAX_EPOCHS and epochs_matter:
            r = out("epochs+1", {"epochs": epochs + 1}, f"Training {epochs + 1} epochs instead of {epochs} "
                    f"lowers the loss further and lifts the score above {score_s}.",
                    f"Loss was still falling ({_pct(signals.get('tail_drop'))} over the last quarter): undertrained.")
            if r:
                return r
        rub = [(k, v.get("mean")) for k, v in (metrics.get("by_rubric") or {}).items() if v.get("mean") is not None]
        weakest = min(rub, key=lambda kv: (kv[1], kv[0]), default=None)
        if weakest and weakest[1] < defaults.SUGGEST_WEAK_RUBRIC:
            r = out(f"targeted_data:rubric:{weakest[0]}", {},
                       f"Adding rows that model excellent {weakest[0]} raises its judge mean from "
                       f"{weakest[1]:.2f} to at least {min(5.0, weakest[1] + 0.5):.2f}.",
                       f"`{weakest[0]}` is the weakest rubric axis (mean {weakest[1]:.2f}/5); see the judge evidence above.")
            if r:
                return r
        last_two = [p.get("accepted") for p in plan_history[-2:]]
        r_now = int(cfg.get("lora_r") or t.get("lora_r") or 0)
        from .profile import vram_need_fraction  # need vs the VRAM free when that run started (not the card total)
        vram_frac = vram_need_fraction(t) if t.get("vram_total_mb") or t.get("vram_free_mb") else None
        if (len(last_two) == 2 and last_two == [False, False] and 0 < r_now < defaults.SUGGEST_MAX_LORA_R
                and vram_frac is not None and vram_frac < defaults.VRAM_STEP_UP_BELOW):
            r = out("rank_up", {"lora_r": r_now * 2, "lora_alpha": r_now * 4},
                    f"Doubling LoRA rank to {r_now * 2} gives the adapter enough capacity to beat the champion.",
                    f"Two rejections in a row with VRAM headroom (the run needed {_pct(vram_frac)} of "
                    f"{'the VRAM free when it started' if t.get('vram_free_mb') else 'the card'}): capacity may be "
                    "the limit.")
            if r:
                return r
        return out("targeted_data:lowest_items", {}, f"Adding rows like the lowest-scoring item types lifts "
                   f"the score above {score_s}.",
                   "No single dominant failure: target the kinds of input where the model scored lowest.")

    result = pick()
    if result is None:  # every applicable rule was skipped (already tried and rejected)
        why = ("The last data change was rejected and no training rule applies: try data of a DIFFERENT kind "
               "(other input categories, or real rows from the user) rather than more of the same."
               if data_just_rejected else "Hyper-parameter changes were already tried without success; improve the data.")
        result = {"change": "targeted_data:lowest_items", "changes": {},
                  "hypothesis": f"Adding rows like the lowest-scoring item types lifts the score above {score_s}.",
                  "rationale": why}
    return result


# ---- gathering ------------------------------------------------------------------------------


def _count_rows(path: Path) -> int:
    if not path.exists():
        return 0
    with open(path, encoding="utf-8-sig") as f:
        return sum(1 for line in f if line.strip())


def _since(rows: list[dict[str, Any]], ts: str | None) -> list[dict[str, Any]]:
    if not ts:
        return rows
    cut = parse_iso(ts)
    keep = []
    for r in rows:
        try:
            if parse_iso(str(r.get("ts"))) > cut:
                keep.append(r)
        except (TypeError, ValueError):
            keep.append(r)
    return keep


def usage_summary(rows: list[dict[str, Any]], forbidden: set[tuple[str, ...]]) -> dict[str, Any]:
    ratings = [r["rating"] for r in rows if isinstance(r.get("rating"), (int, float))]
    return {"n": len(rows), "mean_rating": round(sum(ratings) / len(ratings), 2) if ratings else None,
            "low": sum(1 for x in ratings if x <= 2),
            "corrections": sum(1 for r in rows if r.get("correction")),
            "comments": [safe_snippet(r["comment"], forbidden) for r in rows if r.get("comment")][:8]}


def gather_data_stats(pp: ProjectPaths, usage_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Trainable pool by source, as `ftm data build` would see it (golden, duplicate, near-golden
    and invalid rows excluded: the golden rows stay in data/real|synthetic files, so raw line
    counts overstate the pool by up to GOLDEN_SIZE). Falls back to raw counts if stats fail."""
    from .data import data_stats, read_golden_rows
    golden_rows = read_golden_rows(pp)
    n_golden = len(golden_rows)  # core + extension items (shown)
    # only core items sit inside data/real|synthetic files; extensions live in data/golden_<tag>.jsonl
    n_core = sum(1 for g in golden_rows if g.get("golden_set") == "core")
    try:
        tp = data_stats(pp)["train_pool"]
        pool = {s: int((tp.get("by_source") or {}).get(s, 0)) for s in ("real", "synthetic", "feedback")}
        total = int(tp.get("rows", sum(pool.values())))
    except (FtmError, OSError, KeyError, TypeError, ValueError):
        # r<NNN>-ratings.jsonl corrections are golden items: `ftm data build` drops them as golden duplicates
        pool = {s: sum(_count_rows(p) for p in sorted(pp.source_dir(s).glob("*.jsonl"))
                       if not p.name.endswith("-ratings.jsonl"))
                for s in ("real", "synthetic", "feedback")}
        total = max(0, sum(pool.values()) - n_core)
    return {"pool": pool, "pool_total": total, "golden": n_golden,
            "usage_corrections": sum(1 for r in usage_rows if r.get("correction"))}


def plan_history(pp: ProjectPaths, round: int, accepted_now: bool) -> list[dict[str, Any]]:
    decided = {int(e["round"]): bool(e.get("accepted")) for e in read_jsonl(pp.ledger)
               if isinstance(e, dict) and isinstance(e.get("round"), int)}
    hist = []
    for r in range(1, round + 1):
        plan = read_json(pp.round_dir(r) / "plan.json", default=None)
        if plan is None:
            continue
        hist.append({"round": r, "hypothesis": plan.get("hypothesis", ""), "changes": plan.get("changes") or {},
                     "accepted": accepted_now if r == round else decided.get(r)})
    return hist


# ---- feedback.md ----------------------------------------------------------------------------


def _describe_check(check: dict[str, Any]) -> str:
    t = check.get("type")
    return {
        "json_valid": "output must parse as JSON",
        "json_schema": "output must match the spec's JSON schema",
        "max_chars": f"output must be at most {check.get('value')} characters",
        "regex": f"output must match /{check.get('pattern')}/",
        "not_regex": f"output must not match /{check.get('pattern')}/",
        "field_match": f"values at `{check.get('path')}` must overlap the reference",
        "exact_match": "output must equal the reference",
        "no_extra_text": "no text outside the JSON value",
    }.get(str(t), str(t))


def _all_answers_note(m: dict[str, Any], names: list[str]) -> str:
    """' Over all K answers per item the pass rate is ...' when eval sampled each item K > 1 times."""
    k = int(m.get("eval_samples") or 1)
    rates = [(n, (m.get("by_check") or {}).get(n)) for n in names]
    rates = [(n, v) for n, v in rates if isinstance(v, (int, float))]
    if k <= 1 or not rates:
        return ""
    return (f" Counts and examples are from each item's first answer; over all {k} answers per item the pass "
            "rate is " + ", ".join(f"{v:.0%} for `{n}`" for n, v in rates)
            + " (the rate acceptance criteria and the suggestion use).")


def render_feedback(ctx: dict[str, Any]) -> str:
    """feedback.md text (§12) from the gathered context (pure)."""
    m, cm, spec = ctx["metrics"], ctx.get("champion_metrics"), ctx["spec"]
    fb: set[tuple[str, ...]] = ctx["forbidden"]
    items, outputs, judgments = ctx["items"], ctx["outputs"], ctx["judgments"]
    shapes = failure_shapes(outputs.values())
    r = ctx["round"]
    L: list[str] = [f"# Round {r} feedback: {ctx['project']}", ""]

    # Outcome
    before = ctx["champion_before"] if ctx["champion_before"] is not None else "none"
    after = ctx["champion_after"] if ctx["champion_after"] is not None else "none"
    verdict = "ACCEPTED" if ctx["accepted"] else "REJECTED"
    L += ["## Outcome", "", f"**{verdict}**. Champion before: {before}; after: {after}."]
    if ctx.get("paused"):
        L.append(f"Loop **paused**: {ctx['pause_reason']}.")
    L.append("")
    L += [f"- {x}" for x in ctx["reasons"]]
    L += ["", "| metric | this round | champion |", "|---|---|---|"]
    for k in ("check_pass_rate", "quality", "score", "win_rate", "tokens_per_sec", "judge_user_agreement"):
        L.append(f"| {k} | {_f(m.get(k))} | {_f((cm or {}).get(k)) if cm else 'n/a'} |")
    pw = m.get("pairwise") or {}
    if m.get("n_pairwise"):
        src_wr = ", ".join(f"{s} {_f(v.get('win_rate'))} (n {v.get('n')})"
                           for s, v in (m.get("by_source") or {}).items() if v.get("win_rate") is not None)
        p = pw.get("sign_test_p")
        line = (f"Pairwise vs champion: {pw.get('wins')} won / {pw.get('losses')} lost / {pw.get('ties')} tied; "
                f"one-sided sign test p = {'n/a' if p is None else f'{p:.3f}'} over "
                f"{(pw.get('wins') or 0) + (pw.get('losses') or 0)} decisive verdicts (a small p means the wins "
                f"are unlikely if both models were equal). Win rate by source: {src_wr or 'n/a'}. "
                "Reporting only: the accept rule above is unchanged.")
        L += ["", line]
    L.append("")

    # Acceptance criteria
    L += ["## Acceptance criteria", "", "| id | criterion | metric | value | threshold | met |", "|---|---|---|---|---|---|"]
    for cid, c in (m.get("by_criterion") or {}).items():
        met = "n/a" if c.get("met") is None else ("yes" if c["met"] else "**no**")
        desc = " ".join(str(c.get("description", "")).split()).replace("|", "/")
        L.append(f"| {cid} | {desc} | {c.get('metric')} | {_f(c.get('value'))} | {_f(c.get('threshold'))} | {met} |")
    if not m.get("by_criterion"):
        L.append("| - | no acceptance criteria in spec | | | | |")
    L.append("")

    # Failing checks
    L += ["## Failing checks", ""]
    try:
        from .graders import resolved_checks
        check_defs = dict(resolved_checks(spec))
    except FtmError:
        check_defs = {}
    clusters: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        for name, ok in it["checks"].items():
            if not ok:
                clusters.setdefault(name, []).append(it)
    # checks that fail only on extra sampled answers: no first-answer examples, but they count in the rates
    flaky = sorted(n for n, v in (m.get("by_check") or {}).items()
                   if isinstance(v, (int, float)) and v < 1 and n not in clusters)
    flaky = flaky if int(m.get("eval_samples") or 1) > 1 else []
    if not clusters:
        L.append("No check fails on the first answer of any item." if flaky else
                 "No check failures." if any(it["checks"] for it in items) else "The spec has no deterministic checks.")
    for name in flaky:
        L.append(f"- **{name}**: passes on every item's first answer but fails on some extra sampled answers."
                 + _all_answers_note(m, [name]))
    # checks failing on exactly the same items share a root cause: report them as one cluster
    groups: dict[tuple[str, ...], list[str]] = {}
    for name, failed in clusters.items():
        groups.setdefault(tuple(it["id"] for it in failed), []).append(name)
    for ids, names in sorted(groups.items(), key=lambda kv: (-len(kv[0]), sorted(kv[1]))):
        names = sorted(names)
        failed = clusters[names[0]]
        descs = []
        for name in names:
            check = check_defs.get(name) or next((c for n, c in check_defs.items()
                                                  if name.split(":", 1)[-1] == n or c.get("name") == name), None)
            descs.append(_describe_check(check) if check else "check failed")
        label = ", ".join(f"**{n}**" for n in names)
        together = " together" if len(names) > 1 else ""
        L.append(f"- {label}: {len(ids)}/{len(items)} items fail{together} ({'; '.join(descs)})."
                 + _all_answers_note(m, names))
        reasons: dict[str, int] = {}
        for it in failed:
            details = outputs.get(it["id"], {}).get("check_details") or {}
            for why in {details.get(n) for n in names if details.get(n)}:
                key = safe_snippet(why, fb)
                reasons[key] = reasons.get(key, 0) + 1
        for name in names:
            counts = shapes.get(name)
            if counts and sum(counts.values()):
                L.append(f"  - shape of the {sum(counts.values())} `{name}` failures: {counts['extra']} list more "
                         f"values than the reference (invented or over-extracted entries), {counts['missing']} "
                         f"fewer (missed entries), {counts['wrong']} as many but wrong values")
        for why, n in sorted(reasons.items(), key=lambda kv: -kv[1])[:defaults.FEEDBACK_MAX_EXAMPLES]:
            L.append(f"  - reason ({n}x): {why}")
        for it in failed[:defaults.FEEDBACK_MAX_EXAMPLES]:
            L.append(f"  - {it['id']} ({it['source']}) output: \"{safe_snippet(outputs.get(it['id'], {}).get('output'), fb)}\"")
    L.append("")

    # Rubric
    L += ["## Rubric axes (lowest first)", ""]
    rub = sorted(((k, v) for k, v in (m.get("by_rubric") or {}).items() if v.get("mean") is not None),
                 key=lambda kv: kv[1]["mean"])
    if not rub:
        L.append("No judge scores recorded.")
    for axis, v in rub:
        champ = f", champion {v['champion_mean']:.2f}" if v.get("champion_mean") is not None else ""
        L.append(f"- **{axis}**: mean {v['mean']:.2f}/5 over {v['n']} items{champ}.")
        low = sorted((j for j in judgments.values() if isinstance((j.get("candidate_scores") or {}).get(axis), (int, float))
                      and j["candidate_scores"][axis] < 5 and j.get("evidence")),
                     key=lambda j: (j["candidate_scores"][axis], str(j.get("id"))))
        for j in low[:defaults.FEEDBACK_MAX_EXAMPLES]:
            L.append(f"  - {j['id']} candidate scored {j['candidate_scores'][axis]}; judge evidence "
                     f"{safe_snippet(j['evidence'], fb)}")
    L.append("")

    # User ratings
    ratings = ctx["ratings"]
    L += ["## User ratings", ""]
    if ctx.get("veto"):
        L.append("**The user vetoed this round.**")
    if not ratings:
        L.append("The user did not rate items this round.")
    else:
        vals = [x["rating"] for x in ratings.values()]
        L.append(f"{len(vals)} item(s) rated, mean {sum(vals) / len(vals):.2f}/5; judge-user agreement "
                 f"{_f(m.get('judge_user_agreement'))}.")
        for x in ratings.values():
            extra = f" - \"{safe_snippet(x['comment'], fb)}\"" if x.get("comment") else ""
            corr = " (correction given)" if x.get("correction") else ""
            L.append(f"- {x['id']}: {x['rating']}/5{extra}{corr}")
        if ctx.get("feedback_file"):
            L.append(f"Corrections were saved as feedback rows in `{ctx['feedback_file']}` (they are golden items, "
                     "so `ftm data build` drops them as near-golden; use them as models for NEW rows).")
    L.append("")

    # MCP usage
    u = ctx["usage"]
    L += ["## MCP usage ratings since the last round", ""]
    if not u["n"]:
        L.append("No `rate_output` ratings since the last round.")
    else:
        L.append(f"{u['n']} rating(s), mean {_f(u['mean_rating'], 2)}/5, {u['low']} rated <= 2, "
                 f"{u['corrections']} correction(s) (become source=feedback rows at the next `ftm data build`).")
        L += [f"- \"{c}\"" for c in u["comments"]]
    L.append("")

    # Per-source
    L += ["## Per-source quality", "", "| source | n | check_pass_rate | quality | score |", "|---|---|---|---|---|"]
    for s, v in (m.get("by_source") or {}).items():
        L.append(f"| {s} | {v['n']} | {_f(v.get('check_pass_rate'))} | {_f(v.get('quality'))} | {_f(v.get('score'))} |")
    src = m.get("by_source") or {}
    rq, sq = (src.get("real") or {}).get("score"), (src.get("synthetic") or {}).get("score")
    if rq is not None and sq is not None:
        gap = sq - rq
        note = (f"**Gap {gap:+.3f} > {defaults.SYNTH_REAL_GAP_WARN}: synthetic data is off-distribution.**"
                if abs(gap) > defaults.SYNTH_REAL_GAP_WARN else f"Synthetic vs real gap {gap:+.3f} (ok).")
        L += ["", note]
    L.append("")

    # Hardware
    t = ctx["telemetry"]
    L += ["## Hardware", ""]
    peak, total = _num(t.get("peak_vram_mb")), _num(t.get("vram_total_mb"))
    L.append(f"- peak VRAM: {f'{peak:.0f} / {total:.0f} MB ({100 * peak / total:.0f}%)' if peak and total else 'n/a'}")
    if peak and _num(t.get("vram_free_mb")):
        from .profile import vram_need_fraction
        L.append(f"- VRAM headroom: the run needed {100 * (vram_need_fraction(t) or 0):.0f}% of the "
                 f"{_num(t.get('vram_free_mb')):.0f} MB free when it started (peak + CUDA context"
                 + (", with what Windows frees under pressure" if t.get("os") == "windows" else "")
                 + f"); the engine steps batch up below {defaults.VRAM_STEP_UP_BELOW:.0%} and down above "
                 f"{defaults.VRAM_STEP_DOWN_ABOVE:.0%}")
    L.append(f"- tokens/s: {_f(m.get('tokens_per_sec'), 1)} (target {ctx['min_tps']})")
    L.append(f"- chosen quant: {m.get('chosen_quant') or 'n/a'}")
    if t:
        L.append(f"- OOM retries: {t.get('oom_retries', 'n/a')}; train time: {_f(_num(t.get('train_seconds')), 0)} s; "
                 f"precision {t.get('precision', 'n/a')}, seq_len {t.get('seq_len', 'n/a')}, batch "
                 f"{t.get('batch_size', 'n/a')} x {t.get('grad_accum', 'n/a')}, LoRA r {t.get('lora_r', 'n/a')}")
        passes = _passes(t, int(_num(t.get("epochs")) or defaults.EPOCHS))
        sig = _loss_signals(t.get("loss_curve"), passes)
        if sig.get("tail_mean") is not None:
            line = (f"- train loss: last-quarter mean {sig['tail_mean']:.3f}, "
                    f"{_pct(abs(sig['tail_drop']))} {'lower' if sig['tail_drop'] >= 0 else 'higher'} than the quarter "
                    f"before ({passes:g} pass(es) over the data)")
            if sig.get("replay_drop"):
                line += ("; that stretch re-sees rows already trained on, so a falling loss there is expected and "
                         "is not a sign of under-training")
            L.append(line)
    else:
        L.append("- training: none this round (no telemetry.json; baseline or untrained model)")
    L.append("")

    # Suggestion
    s = ctx["suggestion"]
    change_args = " ".join(f"--change {k}={v}" for k, v in (s.get("changes") or {}).items())
    L += ["## Suggested next change", "",
          f"**{s['change']}**" + (f" (`{change_args}`)" if change_args else ""), "",
          f"Hypothesis: {s['hypothesis']}", "", f"Why: {s['rationale']}", "",
          f"Next: generate any targeted data, then `ftm plan --hypothesis \"{shell_safe(s['hypothesis'])}\""
          + (f" {change_args}" if change_args else "") + "`.", ""]
    return "\n".join(L)


# ---- decide ---------------------------------------------------------------------------------


def _prune(pp: ProjectPaths, client: OllamaOps, rounds: list[int]) -> tuple[list[str], list[str]]:
    pruned, warnings = [], []
    for r in rounds:
        name = pp.ollama_model(r)
        try:
            existed = client.delete(name)
            if existed is not False:
                pruned.append(name)
        except Exception as e:  # noqa: BLE001 - pruning is best-effort
            if not _is_missing(e):
                warnings.append(f"could not remove {name}: {e}")
        rd = pp.round_dir(r)
        if rd.exists():
            for f in rd.rglob("*.gguf"):
                try:
                    f.unlink()
                except OSError as e:
                    warnings.append(f"could not delete {f}: {e}")
            for leftover in (rd / "export_tmp", rd / "merged"):  # export_tmp: an interrupted export
                if leftover.is_dir():
                    shutil.rmtree(leftover, ignore_errors=True)
    return pruned, warnings


def decide(paths: Paths, pp: ProjectPaths, project: Project, spec: Any, round: int,
           ollama_client: OllamaOps | None = None) -> dict[str, Any]:
    """Accept or reject `round`, promote/prune models, write metrics/decision/feedback, update state."""
    from .data import assert_same_exam, eval_golden_versions, eval_summary, read_golden_rows
    rd = pp.round_dir(round)
    data = load_round_inputs(pp, round)
    champ_before = project.champion_round
    if champ_before is not None and champ_before != round:
        assert_same_exam(pp, round, champ_before)
    metrics = compute_metrics(pp, spec, round)
    veto = bool((read_json(rd / "veto.json", default={}) or {}).get("veto"))

    champion_metrics = None
    if champ_before is not None and champ_before != round:
        champion_metrics = read_metrics(pp, champ_before)
        champ_exam = eval_golden_versions(pp, champ_before, eval_summary(pp, champ_before))
        # metrics from before `ftm eval --champion` describe the old exam: recompute them
        if champion_metrics is None or (champion_metrics.get("golden_versions")
                                        or eval_golden_versions(pp, champ_before, None)) != champ_exam:
            champion_metrics = compute_metrics(pp, spec, champ_before)
        # How far check_pass_rate may drop before it is more than sampling noise (from the answers).
        champ_outputs = read_jsonl(pp.round_dir(champ_before) / "eval" / "outputs.jsonl")
        noise = check_noise(data["outputs"], [o for o in champ_outputs if isinstance(o, dict)])
        if noise is not None:
            metrics["check_noise"] = noise
    write_json(rd / "metrics.json", metrics)
    if round == 0 or champ_before is None or champ_before == round:
        accepted = True
        reasons = ["PASS round 0 / first model: the baseline is always accepted as the starting champion"]
        if veto:
            reasons.append("NOTE the user vetoed the baseline; it stays champion only until a round beats it")
    else:
        accepted, reasons = accept_rule(metrics, champion_metrics, spec, veto)

    client = ollama_client or default_client()
    pruned: list[str] = []
    warnings: list[str] = []
    timeouts = int((data.get("summary") or {}).get("sample_errors") or 0)
    if timeouts:
        warnings.append(f"{timeouts} extra eval answer(s) timed out and count as check failures: if the GPU "
                        "was busy during the eval, the check rates are low")
    if accepted:
        try:
            client.copy(pp.ollama_model(round), pp.ollama_latest)
        except FtmError as e:
            if e.code != "MODEL_MISSING":
                raise
            # past `trained`, plain `ftm export` is WRONG_STATE: only --reexport rebuilds the measured model
            cmd = f"ftm export --reexport --round {round} --project {project.name}"
            raise FtmError("MODEL_MISSING", e.message,
                           hint=f"Round {round}'s Ollama model {pp.ollama_model(round)} was removed after its export. "
                                f"Rebuild it with `{cmd}` (same quant; the round's eval/judge/rating results are "
                                "kept), then run `ftm decide` again.",
                           retryable=True, next_actions=[cmd]) from e
        except Exception as e:
            raise FtmError("OLLAMA_ERROR", f"Could not copy {pp.ollama_model(round)} to {pp.ollama_latest}: {e}",
                           hint="Check that Ollama is running and `ollama list` shows the round's model, then "
                                "run `ftm decide` again.", retryable=True) from e
        registry_update(paths, project.name, champion=pp.ollama_model(round), latest=pp.ollama_latest,
                        round=round, task=spec_get(spec, "task", ""), metrics=key_metrics(metrics))
        keep = {round, champ_before}
        pruned, prune_warnings = _prune(pp, client, [r for r in range(round) if r not in keep])
        warnings += prune_warnings
        project.champion_round = round
        project.consecutive_rejections = 0
    else:
        project.consecutive_rejections += 1
        pruned, prune_warnings = _prune(pp, client, [round])
        warnings += prune_warnings

    pause: list[str] = []
    if not accepted and project.consecutive_rejections >= defaults.PLATEAU_ROUNDS:
        pause.append(f"plateau: {project.consecutive_rejections} consecutive rejected rounds")
    free = free_gb(paths.home)
    if free < defaults.DISK_RESERVE_GB + defaults.DISK_PAUSE_MARGIN_GB:
        pause.append(f"disk: only {free:.1f} GB free (need {defaults.DISK_RESERVE_GB + defaults.DISK_PAUSE_MARGIN_GB:.1f} GB); "
                     "run `ftm prune` or free space")

    # context for the suggestion + feedback
    ledger = [e for e in read_jsonl(pp.ledger) if isinstance(e, dict)]
    last_ts = next((e.get("ts") for e in reversed(ledger) if isinstance(e.get("round"), int) and e["round"] < round), None)
    usage_rows = _since([u for u in read_jsonl(pp.usage_ratings) if isinstance(u, dict)], last_ts)
    golden_inputs = [render_input(o.get("input")) for o in data["outputs"]]
    golden_inputs += [render_input([m for m in (g.get("messages") or []) if m.get("role") == "user"])
                      for g in read_golden_rows(pp)]  # extension inputs are exam items too
    forbidden = forbidden_ngrams(golden_inputs)
    telemetry = dict(data["telemetry"])
    telemetry["train_config"] = read_json(rd / "train_config.json", default={}) or {}
    if not data["telemetry"]:
        telemetry = {}
    history = plan_history(pp, round, accepted)
    stats = gather_data_stats(pp, usage_rows)
    suggestion = suggest_next_change(metrics, champion_metrics, telemetry, history, stats,
                                     check_shapes=failure_shapes(
                                         data["outputs"] if accepted or champ_before is None else
                                         read_jsonl(pp.round_dir(champ_before) / "eval" / "outputs.jsonl")))
    plan = read_json(rd / "plan.json", default={}) or {}
    hypothesis = plan.get("hypothesis") or ("baseline: untuned base model" if round == 0 else "")

    champ_after = project.champion_round
    paused = bool(pause)
    pause_reason = "; ".join(pause) if pause else None
    decision = {"round": round, "accepted": accepted, "reasons": reasons, "champion_before": champ_before,
                "champion_after": champ_after, "veto": veto, "paused": paused, "pause_reason": pause_reason,
                "pruned": pruned, "warnings": warnings, "suggestion": suggestion, "created": now_iso()}
    write_json(rd / "decision.json", decision)
    items = item_scores(data["outputs"], data["judgments"], data["ratings"], rubric_axes(spec))
    feedback_file = pp.source_dir("feedback") / f"{round_name(round)}-ratings.jsonl"
    ctx = {"project": project.name, "round": round, "accepted": accepted, "reasons": reasons,
           "champion_before": champ_before, "champion_after": champ_after, "paused": paused,
           "pause_reason": pause_reason, "metrics": metrics, "champion_metrics": champion_metrics, "spec": spec,
           "items": items, "outputs": {str(o.get("id")): o for o in data["outputs"]},
           # judge evidence names blind slots A/B: carry each item's mapping so it is never read as the candidate's
           "judgments": unblinded_judgments(data["judgments"], read_key_items(pp, round)),
           "ratings": data["ratings"], "veto": veto,
           "usage": usage_summary(usage_rows, forbidden), "telemetry": data["telemetry"],
           "min_tps": min_tokens_per_sec(spec),
           "suggestion": suggestion, "forbidden": forbidden,
           "feedback_file": str(feedback_file) if feedback_file.exists() else None}
    atomic_write_text(rd / "feedback.md", render_feedback(ctx))

    ledger_append(pp, {"round": round, "hypothesis": hypothesis, "accepted": accepted,
                       "metrics": key_metrics(metrics), "reasons": reasons, "champion_round": champ_after,
                       "suggestion": suggestion["change"]})
    if paused:
        project.pause_reason = pause_reason
        project.set_state("paused", f"round {round} {'accepted' if accepted else 'rejected'}; paused: {pause_reason}")
    else:
        project.pause_reason = None
        project.set_state("decided", f"round {round} {'accepted' if accepted else 'rejected'}")
    project.save(pp)
    return {"round": round, "accepted": accepted, "reasons": reasons, "champion_before": champ_before,
            "champion_after": champ_after, "state": project.state, "pause_reason": pause_reason,
            "metrics": key_metrics(metrics), "suggestion": suggestion, "pruned": pruned, "warnings": warnings,
            "metrics_path": str(rd / "metrics.json"), "decision_path": str(rd / "decision.json"),
            "feedback_path": str(rd / "feedback.md")}

