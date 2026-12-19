"""User spot checks: choose a few eval items to show the user, then record their ratings.

`sample_for_rating` picks `defaults.SPOT_CHECK_LOWEST` items with the lowest judge quality,
`defaults.SPOT_CHECK_DISAGREE` with the biggest |check_score - judge quality| disagreement, and
fills the rest at random (seeded by round), so the user's few minutes go where the automatic
signals are weakest. `record_ratings` validates and merges `rounds/rNNN/ratings.jsonl`
(`{"id", "rating": 1-5, "comment", "correction"}`), writes corrections as `source=feedback`
records to `data/feedback/r<NNN>-ratings.jsonl` (regenerated from all of the round's ratings, so
recording twice never duplicates rows), and stores a veto in `rounds/rNNN/veto.json`.
State transitions are the CLI's job.
"""

from __future__ import annotations

import hashlib
import random
from pathlib import Path
from typing import Any

from . import defaults
from .judging import read_key_items, read_records_file, render_input, unblind_evidence
from .paths import ProjectPaths, round_name
from .scoring import judge_norm, rubric_axes
from .util import FtmError, now_iso, read_jsonl, write_json, write_jsonl

RATING_SCALE = (
    "Rate each answer 1-5: 5 = excellent, exactly what you want; 4 = good, minor issues; "
    "3 = okay, usable after edits; 2 = bad, major errors; 1 = unusable or wrong. "
    "(Good / Okay / Bad are recorded as 5 / 3 / 1.) Optionally add a comment, and for a bad "
    "answer a corrected answer (it is not trained on, because golden items never are; it shows the next "
    "round's targeted data what you want). You can also veto the round."
)
WORD_RATINGS = {"excellent": 5, "good": 5, "okay": 3, "ok": 3, "meh": 3, "bad": 1, "terrible": 1}
RECORD_EXAMPLE = '[{"id": "<item id>", "rating": 4, "comment": "optional", "correction": "optional better answer"}]'


def truncate(text: Any, limit: int = defaults.RATING_DISPLAY_CHARS) -> str:
    s = "" if text is None else str(text)
    return s if len(s) <= limit else s[: max(0, limit - 1)].rstrip() + "…"


def _seeded(round: int, seed: int) -> random.Random:
    digest = hashlib.sha256(f"rate:{seed}:{round}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def choose_items(rows: list[dict[str, Any]], k: int, round: int, seed: int = defaults.SEED) -> list[tuple[str, str]]:
    """Pick up to k (id, reason) pairs from rows with `id`, `judge_quality`, `check_score` (pure)."""
    k = max(0, min(k, len(rows)))
    chosen: list[tuple[str, str]] = []
    taken: set[str] = set()

    judged = sorted((r for r in rows if r["judge_quality"] is not None), key=lambda r: (r["judge_quality"], r["id"]))
    for r in judged[: min(defaults.SPOT_CHECK_LOWEST, k)]:
        chosen.append((r["id"], "lowest judge quality"))
        taken.add(r["id"])
    both = [r for r in rows if r["id"] not in taken and r["judge_quality"] is not None and r["check_score"] is not None]
    both.sort(key=lambda r: (-abs(float(r["check_score"]) - r["judge_quality"]), r["id"]))
    for r in both[: max(0, min(defaults.SPOT_CHECK_DISAGREE, k - len(chosen)))]:
        if abs(float(r["check_score"]) - r["judge_quality"]) > 0:
            chosen.append((r["id"], "checks and judge disagree most"))
            taken.add(r["id"])
    rest = sorted(r["id"] for r in rows if r["id"] not in taken)
    _seeded(round, seed).shuffle(rest)
    chosen += [(i, "random") for i in rest[: k - len(chosen)]]
    return chosen


def _outputs(pp: ProjectPaths, round: int) -> list[dict[str, Any]]:
    path = pp.round_dir(round) / "eval" / "outputs.jsonl"
    if not path.exists():
        raise FtmError("NO_EVAL", f"Round {round} has no eval/outputs.jsonl.",
                       hint="Run `ftm eval` (and judge the round) before asking the user to rate.")
    return [r for r in read_jsonl(path) if isinstance(r, dict)]


def sample_for_rating(pp: ProjectPaths, spec: Any, round: int, k: int = defaults.SPOT_CHECK_K,
                      seed: int = defaults.SEED) -> dict[str, Any]:
    """Items for the user to rate, with display-truncated input/output/reference."""
    if k < 1:
        raise FtmError("BAD_ARGS", "k must be >= 1.", hint=f"Use the default ({defaults.SPOT_CHECK_K}).")
    outputs = _outputs(pp, round)
    judgments = {str(j.get("id")): j for j in read_jsonl(pp.round_dir(round) / "judge" / "judgments.jsonl")
                 if isinstance(j, dict)}
    keys = read_key_items(pp, round)
    axes = rubric_axes(spec)
    by_id = {str(o.get("id")): o for o in outputs}
    rows = [{"id": i, "judge_quality": judge_norm((judgments.get(i) or {}).get("candidate_scores"), axes),
             "check_score": o.get("check_score") if (o.get("checks") or {}) else None}
            for i, o in by_id.items()]
    items = []
    for item_id, reason in choose_items(rows, k, round, seed):
        o, j = by_id[item_id], judgments.get(item_id) or {}
        row = next(r for r in rows if r["id"] == item_id)
        items.append({
            "id": item_id, "reason": reason, "source": o.get("source"),
            "input": truncate(render_input(o.get("input"))),
            "output": truncate(o.get("output")),
            "reference": truncate(o.get("reference")),
            "failed_checks": sorted(n for n, ok in (o.get("checks") or {}).items() if not ok),
            "judge_quality": row["judge_quality"],
            # A/B slot text with the item's mapping in front: never shown as if A were this output
            "judge_evidence": truncate(unblind_evidence(j.get("evidence"), keys.get(item_id)),
                                       defaults.FEEDBACK_SNIPPET_CHARS * 2),
        })
    sample = {"round": round, "k": k, "created": now_iso(), "ids": [i["id"] for i in items]}
    write_json(pp.round_dir(round) / "rating_sample.json", sample)
    return {"round": round, "items": items, "scale": RATING_SCALE, "record_format": RECORD_EXAMPLE,
            "sample_path": str(pp.round_dir(round) / "rating_sample.json")}


# ---- recording ------------------------------------------------------------------------------


def _rating_value(v: Any) -> int | None:
    if isinstance(v, str):
        s = v.strip().lower()
        if s in WORD_RATINGS:
            return WORD_RATINGS[s]
        try:
            v = float(s)
        except ValueError:
            return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not float(v).is_integer():
        return None
    return int(v) if 1 <= v <= 5 else None


def validate_ratings(rows: list[Any], known_ids: set[str]) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Normalise raw rating rows (pure). Returns ({id: row}, problems)."""
    valid: dict[str, dict[str, Any]] = {}
    problems: list[str] = []
    for n, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            problems.append(f"entry {n}: not a JSON object")
            continue
        item_id = str(row.get("id", "")).strip()
        if not item_id:
            problems.append(f"entry {n}: missing id")
            continue
        if item_id not in known_ids:
            problems.append(f"id {item_id}: not an eval item of this round")
            continue
        rating = _rating_value(row.get("rating"))
        if rating is None:
            problems.append(f"id {item_id}: rating {row.get('rating')!r} must be an integer 1-5 (or good/okay/bad)")
            continue
        comment, correction = row.get("comment") or "", row.get("correction") or ""
        if not isinstance(comment, str) or not isinstance(correction, str):
            problems.append(f"id {item_id}: comment and correction must be strings")
            continue
        valid[item_id] = {"id": item_id, "rating": rating, "comment": comment.strip(),
                          "correction": correction.strip()}
    return valid, problems


def _prompt_messages(item_id: str, golden: dict[str, dict[str, Any]], output: dict[str, Any]) -> list[dict[str, str]]:
    """The item's input messages (no final assistant turn): golden record first, eval input second."""
    rec = golden.get(item_id)
    msgs = rec.get("messages") if rec else None
    if not isinstance(msgs, list):
        inp = output.get("input")
        msgs = inp.get("messages") if isinstance(inp, dict) else inp
    if isinstance(msgs, list):
        msgs = [{"role": str(m.get("role")), "content": str(m.get("content", ""))} for m in msgs if isinstance(m, dict)]
        while msgs and msgs[-1]["role"] == "assistant":
            msgs.pop()
        if msgs:
            return msgs
    return [{"role": "user", "content": render_input(output.get("input"))}]


def correction_records(ratings: dict[str, dict[str, Any]], outputs: dict[str, dict[str, Any]],
                       golden: dict[str, dict[str, Any]], round: int) -> list[dict[str, Any]]:
    """source=feedback training records from ratings that carry a correction (pure)."""
    rows = []
    for item_id, r in ratings.items():
        if not r.get("correction") or item_id not in outputs:
            continue
        msgs = _prompt_messages(item_id, golden, outputs[item_id])
        rows.append({"id": f"fb-{round_name(round)}-{item_id}",
                     "messages": msgs + [{"role": "assistant", "content": r["correction"]}],
                     "source": "feedback",
                     "meta": {"origin": "ratings", "round": round, "golden_id": item_id,
                              "rating": r["rating"], "comment": r.get("comment", ""),
                              "tags": ["user-correction", "from-golden"]}})
    return rows


def record_ratings(pp: ProjectPaths, round: int, file: Path | None = None, skip: bool = False,
                   veto: bool = False) -> dict[str, Any]:
    """Record the user's ratings (or a skip) and/or a veto for `round`."""
    if file and skip:
        raise FtmError("BAD_ARGS", "Pass either a ratings file or --skip, not both.",
                       hint="Use --skip only when the user declines to rate.")
    if not file and not skip and not veto:
        raise FtmError("NO_RATINGS", "Nothing to record.",
                       hint="Pass --file <ratings.json>, or --skip when the user declines (add --veto to reject the round).")
    rd = pp.round_dir(round)
    outputs = {str(o.get("id")): o for o in _outputs(pp, round)}
    path = rd / "ratings.jsonl"
    existing = {str(r.get("id")): r for r in read_jsonl(path) if isinstance(r, dict)}
    recorded = 0
    skipped = False
    if file:
        rows = read_records_file(Path(file), ("ratings", "items"))
        valid, problems = validate_ratings(rows, set(outputs))
        if problems or not valid:
            raise FtmError("BAD_RATINGS",
                           f"{len(problems)} problem(s) in {Path(file).name}: " + "; ".join(problems[:25])
                           if problems else f"{Path(file).name} contains no ratings.",
                           hint=f"Each entry needs an eval item id and rating 1-5, e.g. {RECORD_EXAMPLE}",
                           retryable=True)
        existing.update(valid)
        recorded = len(valid)
        write_jsonl(path, [existing[i] for i in outputs if i in existing])
    elif skip or not path.exists():
        skipped = True
        if not path.exists():
            write_jsonl(path, [])

    feedback_file = None
    if recorded:
        from .data import read_golden_rows
        golden = {str(g.get("id")): g for g in read_golden_rows(pp)}  # core + extension items
        fb_rows = correction_records(existing, outputs, golden, round)
        target = pp.source_dir("feedback") / f"{round_name(round)}-ratings.jsonl"
        if fb_rows:
            write_jsonl(target, fb_rows)
            feedback_file = str(target)
        elif target.exists():
            target.unlink()
    if veto:
        write_json(rd / "veto.json", {"round": round, "veto": True, "ts": now_iso()})
    ratings = list(existing.values())
    return {"round": round, "recorded": recorded, "total_rated": len(ratings), "skipped": skipped,
            "veto": bool(veto) or (rd / "veto.json").exists(),
            "mean_rating": _r3(sum(r["rating"] for r in ratings) / len(ratings)) if ratings else None,
            "corrections": sum(1 for r in ratings if r.get("correction")),
            "feedback_file": feedback_file, "ratings": str(path)}


def _r3(x: float) -> float:
    return round(x, 3)
