"""Round metrics and the accept rule (ARCHITECTURE §11).

Pure functions do the maths (`item_scores`, `aggregate`, `criteria_status`, `accept_rule`);
`compute_metrics(pp, spec, round)` only gathers the round's files and calls them.

Per item:
  judge_norm   = sum(w * (score - 1) / 4) / sum(w)  over the spec's rubric axes (0-1)
  item_quality = (rating - 1) / 4 when the user rated the item, else judge_norm
  item_score   = 0.5 * check_score + 0.5 * item_quality when the item has checks, else item_quality
                 (an item with checks but no quality signal yet scores its check_score alone)

`judge_user_agreement` = 1 - mean |judge_norm - (rating - 1) / 4| over items that have both a
judge score and a user rating (1.0 = the judge agrees perfectly with the user; None = no overlap).

Acceptance-criteria metrics: `check_pass_rate | quality | score | rubric:<id> | check:<name>`, plus
any other numeric top-level metric (`win_rate`, `tokens_per_sec`, ...). Thresholds are 0-1
(spec.py validates that), so `rubric:<id>` is the axis' normalised mean judge score
((mean - 1) / 4); a legacy threshold > 1 is compared against the raw 1-5 mean instead.
`check:<name>` is that check's pass rate; `<name>` is the check's result key (`name`, else type),
a type with exactly one check of it, or a legacy `type:name` key.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from . import defaults
from .paths import ProjectPaths
from .util import FtmError, read_json, read_jsonl

# ---- spec access (Spec dataclass from ftm.spec, or a plain dict) ---------------------------


def as_dict(obj: Any) -> dict[str, Any]:
    """A dataclass / plain object / dict as a dict (shallow)."""
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return obj
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)}
    return dict(vars(obj))


def spec_get(spec: Any, key: str, default: Any = None) -> Any:
    value = spec.get(key, default) if isinstance(spec, dict) else getattr(spec, key, default)
    return default if value is None else value


def rubric_axes(spec: Any) -> list[dict[str, Any]]:
    """[{"id", "description", "anchors", "weight"}] with weight defaulting to 1."""
    axes = []
    for raw in spec_get(spec, "rubric", []) or []:
        d = as_dict(raw)
        axes.append({"id": str(d.get("id")), "description": d.get("description", ""),
                     "anchors": dict(d.get("anchors") or {}), "weight": float(d.get("weight") or 1)})
    return axes


def acceptance_criteria(spec: Any) -> list[dict[str, Any]]:
    return [dict(as_dict(c)) for c in (spec_get(spec, "acceptance_criteria", []) or [])]


def min_tokens_per_sec(spec: Any) -> float:
    targets = as_dict(spec_get(spec, "targets", {}))
    value = targets.get("min_tokens_per_sec")
    if value is None:
        value = spec_get(spec, "min_tokens_per_sec", defaults.MIN_TOKENS_PER_SEC)
    return float(value)


# ---- small numeric helpers ------------------------------------------------------------------


def mean(values: Iterable[float | None]) -> float | None:
    vals = [float(v) for v in values if v is not None]
    return round(sum(vals) / len(vals), 4) if vals else None


def judge_norm(scores: dict[str, Any] | None, axes: list[dict[str, Any]]) -> float | None:
    """Weighted, normalised (0-1) judge quality of one output; None without usable scores."""
    if not scores:
        return None
    weights = {a["id"]: a["weight"] for a in axes} or {k: 1.0 for k in scores}
    num = den = 0.0
    for axis_id, w in weights.items():
        s = scores.get(axis_id)
        if isinstance(s, (int, float)) and not isinstance(s, bool):
            num += w * (float(s) - 1.0) / 4.0
            den += w
    return round(num / den, 4) if den else None


def rating_norm(rating: Any) -> float | None:
    if isinstance(rating, (int, float)) and not isinstance(rating, bool):
        return (float(rating) - 1.0) / 4.0
    return None


# ---- per item -------------------------------------------------------------------------------


def item_scores(outputs: list[dict[str, Any]], judgments: dict[str, dict[str, Any]],
                ratings: dict[str, dict[str, Any]], axes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per eval output: check/judge/user signals, quality, score and the pairwise result.

    `preference` is the judge's pairwise verdict (candidate|champion|tie, None in round 0),
    overridden by a user rating >= 4 (candidate wins) or <= 2 (candidate loses).
    """
    rows = []
    for out in outputs:
        item_id = str(out.get("id"))
        checks = out.get("checks") or {}
        check_score = out.get("check_score_mean", out.get("check_score"))
        if check_score is None and checks:
            check_score = sum(1 for v in checks.values() if v) / len(checks)
        check_pass = out.get("check_pass")
        if check_pass is None and checks:
            check_pass = all(checks.values())
        # Sampled more than once (eval_samples): rates use the pass fractions over the answers.
        frac = out.get("check_pass_frac")
        check_pass_frac = (float(frac) if isinstance(frac, (int, float)) and not isinstance(frac, bool)
                           else None if check_pass is None else (1.0 if check_pass else 0.0))
        checks_frac = {n: float((out.get("checks_frac") or {}).get(n, 1.0 if v else 0.0))
                       for n, v in checks.items()}
        j = judgments.get(item_id) or {}
        jq = judge_norm(j.get("candidate_scores"), axes)
        r = (ratings.get(item_id) or {}).get("rating")
        rq = rating_norm(r)
        quality = rq if rq is not None else jq
        if checks and check_score is not None:
            score = check_score if quality is None else 0.5 * float(check_score) + 0.5 * quality
        else:
            score = quality
        pref = j.get("preference")  # None when the item had no champion output
        if pref is not None and rq is not None:
            if r >= 4:
                pref = "candidate"
            elif r <= 2:
                pref = "champion"
        rows.append({"id": item_id, "source": out.get("source") or "unknown", "checks": checks,
                     "check_pass": check_pass, "check_pass_frac": check_pass_frac, "checks_frac": checks_frac,
                     "check_score": check_score, "judge_quality": jq,
                     "rating": r, "quality": quality,
                     "score": None if score is None else round(score, 4), "preference": pref})
    return rows


# ---- aggregate ------------------------------------------------------------------------------


def sign_test_p(wins: int, losses: int) -> float | None:
    """One-sided sign test: P(at least `wins` of the decisive verdicts) if both models were equal.

    Ties carry no information about which model is better, so only wins + losses count. None
    when no verdict was decisive.
    """
    n = wins + losses
    if n <= 0:
        return None
    return round(sum(math.comb(n, k) for k in range(wins, n + 1)) / 2 ** n, 4)


def _pass_value(i: dict[str, Any]) -> float | None:
    """An item row's check pass as a number (its pass fraction when sampled more than once)."""
    if i.get("check_pass_frac") is not None:
        return float(i["check_pass_frac"])
    return None if i.get("check_pass") is None else (1.0 if i["check_pass"] else 0.0)


def _group(items: list[dict[str, Any]]) -> dict[str, Any]:
    passes = [v for v in (_pass_value(i) for i in items) if v is not None]
    return {"n": len(items), "check_pass_rate": mean(passes),
            "quality": mean(i["quality"] for i in items), "score": mean(i["score"] for i in items)}


def aggregate(items: list[dict[str, Any]], judgments: dict[str, dict[str, Any]],
              axes: list[dict[str, Any]]) -> dict[str, Any]:
    """Round-level numbers from `item_scores` rows (no I/O)."""
    out = _group(items)
    out["mean_check_score"] = mean(i["check_score"] for i in items)
    sources = sorted({i["source"] for i in items})
    out["by_source"] = {s: _group([i for i in items if i["source"] == s]) for s in sources}

    by_rubric: dict[str, Any] = {}
    for a in axes:
        cand = [j["candidate_scores"][a["id"]] for j in judgments.values()
                if isinstance((j.get("candidate_scores") or {}).get(a["id"]), (int, float))]
        champ = [j["champion_scores"][a["id"]] for j in judgments.values()
                 if isinstance((j.get("champion_scores") or {}).get(a["id"]), (int, float))]
        m = mean(cand)
        by_rubric[a["id"]] = {"mean": m, "norm": None if m is None else round((m - 1) / 4, 4),
                              "n": len(cand), "champion_mean": mean(champ), "weight": a["weight"]}
    out["by_rubric"] = by_rubric

    names = sorted({name for i in items for name in i["checks"]})
    out["by_check"] = {n: mean((i.get("checks_frac") or {}).get(n, 1.0 if i["checks"][n] else 0.0)
                               for i in items if n in i["checks"])
                       for n in names}

    pairwise = [i["preference"] for i in items if i["preference"] in ("candidate", "champion", "tie")]
    wins = sum(1 for p in pairwise if p == "candidate")
    ties = sum(1 for p in pairwise if p == "tie")
    out["win_rate"] = round((wins + 0.5 * ties) / len(pairwise), 4) if pairwise else None
    out["n_pairwise"] = len(pairwise)
    # Reporting only (the accept rule is unchanged): how many verdicts were decisive, how surprising
    # the wins are if both models were equal, and where (real vs synthetic items) they came from.
    losses = sum(1 for p in pairwise if p == "champion")
    out["pairwise"] = {"wins": wins, "losses": losses, "ties": ties, "sign_test_p": sign_test_p(wins, losses)}
    for s, g in out["by_source"].items():
        pw = [i["preference"] for i in items if i["source"] == s and i["preference"] in ("candidate", "champion", "tie")]
        g["win_rate"] = (round((pw.count("candidate") + 0.5 * pw.count("tie")) / len(pw), 4) if pw else None)

    both = [abs(i["judge_quality"] - rating_norm(i["rating"])) for i in items
            if i["judge_quality"] is not None and rating_norm(i["rating"]) is not None]
    out["judge_user_agreement"] = round(1 - sum(both) / len(both), 4) if both else None
    out["n_judged"] = sum(1 for i in items if i["judge_quality"] is not None)
    out["n_rated"] = sum(1 for i in items if rating_norm(i["rating"]) is not None)
    return out


def metric_value(metrics: dict[str, Any], metric: str, threshold: float | None = None,
                 spec: Any = None) -> float | None:
    """Value of an acceptance-criterion metric name (see module docstring)."""
    metric = (metric or "").strip()
    if metric.startswith("rubric:"):
        axis = (metrics.get("by_rubric") or {}).get(metric[7:]) or {}
        key = "mean" if threshold is not None and threshold > 1.0 else "norm"
        return axis.get(key)
    if metric.startswith("check:"):
        by_check = metrics.get("by_check") or {}
        ref = metric[6:]
        if ref in by_check:
            return by_check[ref]
        if spec is not None:
            from .graders import resolve_check_name
            try:
                name = resolve_check_name(spec, ref)
            except FtmError:
                name = None
            if name in by_check:
                return by_check[name]
        hits = [v for k, v in by_check.items() if k.split(":", 1)[-1] == ref or k.split(":", 1)[0] == ref]
        return hits[0] if len(hits) == 1 else None
    value = metrics.get(metric)
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def criteria_status(metrics: dict[str, Any], spec: Any) -> dict[str, Any]:
    """{"AC-001": {"value", "threshold", "met", "metric", "verify", "description"}}.

    `met` is None when the metric could not be measured this round (e.g. a human criterion
    without ratings), never silently False.
    """
    out = {}
    for c in acceptance_criteria(spec):
        threshold = c.get("threshold")
        threshold = float(threshold) if isinstance(threshold, (int, float)) else None
        value = metric_value(metrics, str(c.get("metric", "")), threshold, spec)
        met = None if value is None or threshold is None else value >= threshold
        out[str(c.get("id"))] = {"value": value, "threshold": threshold, "met": met,
                                 "metric": c.get("metric"), "verify": c.get("verify"),
                                 "description": c.get("description", "")}
    return out


# ---- I/O wrapper ----------------------------------------------------------------------------


def _by_id(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(r.get("id")): r for r in rows if isinstance(r, dict) and r.get("id") is not None}


def _tokens_per_sec(summary: dict, export: dict, outputs: list[dict]) -> float | None:
    """Eval-measured speed first (what is served, on the real task), then the export benchmark."""
    if isinstance(summary.get("tokens_per_sec"), (int, float)):
        return round(float(summary["tokens_per_sec"]), 2)
    chosen = export.get("chosen_quant")
    for cand in export.get("candidates") or []:
        if cand.get("quant") == chosen and isinstance(cand.get("tokens_per_sec"), (int, float)):
            return round(float(cand["tokens_per_sec"]), 2)
    m = mean(o.get("tokens_per_sec") for o in outputs if isinstance(o.get("tokens_per_sec"), (int, float)))
    return None if m is None else round(m, 2)


def load_round_inputs(pp: ProjectPaths, round: int) -> dict[str, Any]:
    """Every file `compute_metrics` reads; raises NO_EVAL when the round was never evaluated."""
    rd = pp.round_dir(round)
    outputs_path = rd / "eval" / "outputs.jsonl"
    if not outputs_path.exists():
        raise FtmError("NO_EVAL", f"Round {round} has no eval/outputs.jsonl.",
                       hint="Run `ftm eval` for this round (after export) before judging or deciding.",
                       next_actions=["ftm next"])
    return {
        "outputs": [o for o in read_jsonl(outputs_path) if isinstance(o, dict)],
        "judgments": _by_id(read_jsonl(rd / "judge" / "judgments.jsonl")),
        "ratings": _by_id(read_jsonl(rd / "ratings.jsonl")),
        "summary": read_json(rd / "eval" / "summary.json", default={}) or {},
        "export": read_json(rd / "export.json", default={}) or {},
        "telemetry": read_json(rd / "telemetry.json", default={}) or {},
    }


def by_golden_set(outputs: list[dict[str, Any]], items: list[dict[str, Any]],
                  judgments: dict[str, dict[str, Any]], axes: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Per golden set (core, ext1, ...): n, check_pass_rate, win_rate, pairwise W/L/T (judgments restricted
    to that set's ids) and by_source. None when every output is from one set."""
    set_of = {str(o.get("id")): o.get("golden_set") or "core" for o in outputs}
    sets = list(dict.fromkeys(set_of.values()))
    if len(sets) < 2:
        return None
    out = {}
    for name in sets:
        ids = {i for i, s in set_of.items() if s == name}
        sub = aggregate([i for i in items if i["id"] in ids], {k: j for k, j in judgments.items() if k in ids}, axes)
        out[name] = {k: sub[k] for k in ("n", "check_pass_rate", "win_rate", "pairwise", "by_source")}
    return out


def compute_metrics(pp: ProjectPaths, spec: Any, round: int) -> dict[str, Any]:
    """metrics.json content for a round (§11). Does not write anything."""
    from .data import eval_golden_versions
    data = load_round_inputs(pp, round)
    axes = rubric_axes(spec)
    items = item_scores(data["outputs"], data["judgments"], data["ratings"], axes)
    agg = aggregate(items, data["judgments"], axes)
    telemetry, export = data["telemetry"], data["export"]
    metrics: dict[str, Any] = {
        "round": round,
        **agg,
        "eval_samples": int(data["summary"].get("eval_samples") or 1),
        "tokens_per_sec": _tokens_per_sec(data["summary"], export, data["outputs"]),
        "chosen_quant": export.get("chosen_quant"),
        "peak_vram_mb": telemetry.get("peak_vram_mb"),
        "vram_total_mb": telemetry.get("vram_total_mb"),
        "oom_retries": telemetry.get("oom_retries"),
        "golden_versions": eval_golden_versions(pp, round, data["summary"]),
    }
    sets = by_golden_set(data["outputs"], items, data["judgments"], axes)
    if sets:
        metrics["by_golden_set"] = sets
    metrics["by_criterion"] = criteria_status(metrics, spec)
    return metrics


# ---- accept rule ----------------------------------------------------------------------------


def _fmt(v: Any) -> str:
    return "n/a" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))


def _output_pass(row: dict[str, Any]) -> float | None:
    """An eval outputs.jsonl row's check pass: its pass fraction when sampled, else 1/0, None if unknown."""
    frac = row.get("check_pass_frac")
    if isinstance(frac, (int, float)) and not isinstance(frac, bool):
        return float(frac)
    cp = row.get("check_pass")
    if cp is None and row.get("checks"):
        cp = all((row.get("checks") or {}).values())
    return None if cp is None else (1.0 if cp else 0.0)


def _answers(row: dict[str, Any]) -> int:
    k = row.get("n_samples")
    return int(k) if isinstance(k, int) and not isinstance(k, bool) and k >= 1 else 1


def check_noise(candidate_outputs: list[dict[str, Any]], champion_outputs: list[dict[str, Any]]
                ) -> dict[str, Any] | None:
    """Sampling noise in the check-pass difference candidate - champion, from the eval answers.

    Seed noise shows inside an item: the same model passing on one sampled answer and failing on
    another. Per golden item with K >= 2 answers and pass fraction p, the unbiased per-answer
    variance is p(1-p)K/(K-1); the item's rate then varies by that / K. A side answered once (old
    rounds, `--samples 1`) borrows the other side's per-item variance, which is exactly what it is
    if the two models do not differ. Items the models really pass or fail differently add nothing,
    so churn never widens the margin. Returns {"n", "se", "margin", "answers": {"candidate",
    "champion"}} with se the standard error of the difference of the two check-pass rates and
    margin = max(CHECK_PASS_TOLERANCE, CHECK_NOISE_Z * se). None when no item pairs up on both
    sides, or neither side was sampled more than once (greedy decoding has no sampling noise).
    """
    champ = {str(r.get("id")): r for r in champion_outputs}
    pairs = []
    for c in candidate_outputs:
        h = champ.get(str(c.get("id")))
        if h is not None and _output_pass(c) is not None and _output_pass(h) is not None:
            pairs.append((c, h))
    kc = max((_answers(c) for c, _ in pairs), default=1)
    kh = max((_answers(h) for _, h in pairs), default=1)
    if not pairs or (kc < 2 and kh < 2):
        return None

    def var(row: dict[str, Any]) -> float | None:
        k, p = _answers(row), _output_pass(row)
        return None if k < 2 or p is None else p * (1 - p) * k / (k - 1)

    total = 0.0
    for c, h in pairs:
        vc, vh = var(c), var(h)
        vc = vh if vc is None else vc
        vh = vc if vh is None else vh
        total += (vc or 0.0) / _answers(c) + (vh or 0.0) / _answers(h)
    n = len(pairs)
    se = total ** 0.5 / n
    return {"n": n, "se": round(se, 4), "answers": {"candidate": kc, "champion": kh},
            "margin": round(max(defaults.CHECK_PASS_TOLERANCE, defaults.CHECK_NOISE_Z * se), 4)}


def accept_rule(candidate: dict[str, Any], champion: dict[str, Any] | None, spec: Any,
                veto: bool) -> tuple[bool, list[str]]:
    """Apply §11 to candidate vs champion metrics. Returns (accepted, reasons).

    Every rule contributes one reason line prefixed PASS/FAIL so the user can see why.
    With no champion (first model) the candidate is accepted unless vetoed.
    """
    reasons: list[str] = []
    ok = True
    if champion is None:
        reasons.append("PASS no champion yet: the first model becomes the champion")
    else:
        c_cpr, h_cpr = candidate.get("check_pass_rate"), champion.get("check_pass_rate")
        if c_cpr is None or h_cpr is None:
            reasons.append("PASS check_pass_rate: no deterministic checks to compare")
        else:
            noise = candidate.get("check_noise") or {}
            margin = noise.get("margin")
            if isinstance(margin, (int, float)) and margin > defaults.CHECK_PASS_TOLERANCE:
                k = noise.get("answers") or {}
                why = (f"{defaults.CHECK_NOISE_Z} x {_fmt(float(noise.get('se')))} sampling-noise standard error, "
                       f"{k.get('candidate')} vs {k.get('champion')} answers per item: a smaller drop is noise")
            else:
                margin, why = defaults.CHECK_PASS_TOLERANCE, f"{defaults.CHECK_PASS_TOLERANCE}"
            floor = h_cpr - margin
            good = c_cpr >= floor - 1e-9
            ok &= good
            reasons.append(f"{'PASS' if good else 'FAIL'} check_pass_rate {_fmt(c_cpr)} "
                           f"{'>=' if good else '<'} {_fmt(floor)} (champion {_fmt(h_cpr)} - {why})")
        win = candidate.get("win_rate")
        if win is not None:
            good = win >= defaults.WIN_RATE_ACCEPT - 1e-9
            ok &= good
            reasons.append(f"{'PASS' if good else 'FAIL'} win_rate {_fmt(win)} "
                           f"{'>=' if good else '<'} {defaults.WIN_RATE_ACCEPT} "
                           f"over {candidate.get('n_pairwise', '?')} pairwise judgments")
        else:
            c_s, h_s = candidate.get("score"), champion.get("score")
            if c_s is None or h_s is None:
                ok = False
                reasons.append("FAIL no pairwise judgments and no comparable score: judge the round first")
            else:
                need = h_s + defaults.SCORE_MARGIN
                good = c_s >= need - 1e-9
                ok &= good
                reasons.append(f"{'PASS' if good else 'FAIL'} score {_fmt(c_s)} {'>=' if good else '<'} "
                               f"{_fmt(need)} (champion {_fmt(h_s)} + {defaults.SCORE_MARGIN}; no pairwise data)")
    target = min_tokens_per_sec(spec)
    tps = candidate.get("tokens_per_sec")
    if tps is None:
        ok = False
        reasons.append(f"FAIL tokens_per_sec not measured (target {target}); re-run `ftm eval`")
    else:
        good = tps >= target
        ok &= good
        reasons.append(f"{'PASS' if good else 'FAIL'} tokens_per_sec {_fmt(tps)} {'>=' if good else '<'} {target}")
    if veto:
        ok = False
        reasons.append("FAIL the user vetoed this round")
    else:
        reasons.append("PASS no user veto")
    return bool(ok), reasons


def key_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    """The compact summary used by the ledger and registry."""
    keys = ("n", "check_pass_rate", "quality", "score", "win_rate", "tokens_per_sec", "chosen_quant",
            "peak_vram_mb", "judge_user_agreement")
    return {k: metrics.get(k) for k in keys}


def read_metrics(pp: ProjectPaths, round: int) -> dict[str, Any] | None:
    return read_json(Path(pp.round_dir(round)) / "metrics.json", default=None)
