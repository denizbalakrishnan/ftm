"""Blind A/B judge packets and recording of judge results (ARCHITECTURE §10).

`make_packets` writes `judge/packet-K.jsonl` (what judge agents read) and `judge/key.json` (the
A/B mapping; never handed to judges). For every item the candidate is A or B by a coin flip
seeded with (seed, round, item id), so a re-run produces identical packets and already recorded
judgments stay valid. Without a champion (round 0) items carry only `A`, the candidate.

`record_judgments` accepts the judges' output (JSON array, `{"judgments": [...]}`, a single
object, JSONL, optionally inside a ```json fence), validates it against the key and the spec's
rubric, maps A/B back to candidate/champion and merges it by id into `judge/judgments.jsonl`, so
packets can be recorded one file at a time. State transitions are the CLI's job: the result says
whether every item is now judged (`complete`).
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

from . import defaults
from .paths import ProjectPaths
from .project import Project
from .scoring import rubric_axes, spec_get
from .util import FtmError, now_iso, read_json, read_jsonl, write_json, write_jsonl

_FENCE_RE = re.compile(r"^\s*```[A-Za-z]*\s*\n(.*?)\n?\s*```\s*$", re.DOTALL)
_FENCE_ANY_RE = re.compile(r"```[A-Za-z]*[ \t]*\r?\n(.*?)\r?\n?[ \t]*```", re.DOTALL)
PREFERENCES = {"a": "A", "b": "B", "tie": "tie"}
MAX_LISTED_PROBLEMS = 25


# ---- shared helpers -------------------------------------------------------------------------


def render_input(inp: Any) -> str:
    """Eval `input` as display text: a string as-is; chat messages as `role: content` lines
    (system messages dropped: the spec's system prompt is the same for every item)."""
    if isinstance(inp, dict) and "messages" in inp:
        inp = inp["messages"]
    if isinstance(inp, list):
        turns = [m for m in inp if isinstance(m, dict) and m.get("role") != "system"]
        if len(turns) == 1 and turns[0].get("role") == "user":
            return str(turns[0].get("content", ""))
        return "\n\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in turns)
    return "" if inp is None else str(inp)


def slot_legend(slots: dict[str, Any] | None) -> str:
    """`[A=candidate, B=champion]` (or the reverse) for one item's key entry; `[A=candidate]` without B."""
    if not slots:
        return "[A/B mapping unknown]"
    return f"[A={slots.get('A')}, B={slots['B']}]" if slots.get("B") else f"[A={slots.get('A')}]"


def unblind_evidence(evidence: Any, slots: dict[str, Any] | None) -> str:
    """Judge evidence names blind slots ("accuracy A: ..."); prefix the item's A/B mapping so it is never
    read as if A were the candidate (feedback.md, the rating sample). Idempotent; "" stays ""."""
    text = evidence if isinstance(evidence, str) else (json.dumps(evidence) if evidence else "")
    text = text.strip()
    if not text or text.startswith(("[A=", "[A/B mapping")):
        return text
    return f"{slot_legend(slots)} {text}"


def read_key_items(pp: ProjectPaths, round: int) -> dict[str, dict[str, Any]]:
    """The round's A/B key (`judge/key.json` items), {} when there is none."""
    key = read_json(pp.round_dir(round) / "judge" / "key.json", default={}) or {}
    items = key.get("items") if isinstance(key, dict) else None
    return items if isinstance(items, dict) else {}


def unblinded_judgments(judgments: dict[str, dict[str, Any]],
                        keys: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Copies of `judgments` whose evidence carries the A/B mapping (also for rows recorded before it did)."""
    return {i: {**j, "evidence": unblind_evidence(j.get("evidence"), keys.get(str(j.get("id", i))))}
            for i, j in judgments.items()}


def _loads_or_none(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def _embedded_array(text: str) -> list[Any] | None:
    """A JSON array surrounded by prose ("Here are the scores: [...] Done."), else None.

    Only when no `{` precedes the first `[`, so JSONL objects that contain arrays are not
    mistaken for one."""
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end <= start or "{" in text[:start]:
        return None
    try:
        obj = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, list) else None


def parse_records_text(text: str, list_keys: tuple[str, ...] = ("judgments", "items", "results")) -> list[Any]:
    """Parse a JSON array / wrapper object / single object / JSONL (fenced or not) into a list."""
    text = text.strip().lstrip("﻿")
    m = _FENCE_RE.match(text)
    if m:
        text = m.group(1).strip()
    if not text:
        return []
    obj = _loads_or_none(text)
    if obj is None:  # prose around a fenced block or a bare array (agents add it despite instructions)
        fenced = _FENCE_ANY_RE.search(text)
        if fenced:
            text = fenced.group(1).strip()
            obj = _loads_or_none(text)
        if obj is None:
            obj = _embedded_array(text)
    if obj is None:
        rows = []
        for i, line in enumerate(text.splitlines(), 1):
            line = line.strip().rstrip(",")
            if not line or line in ("[", "]") or line.startswith("```"):
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise FtmError("BAD_JSON", f"Line {i} is not valid JSON ({e.msg}).",
                               hint="Provide a JSON array, or JSONL with one object per line.") from e
        return rows
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        for k in list_keys:
            if isinstance(obj.get(k), list):
                return obj[k]
        return [obj]
    raise FtmError("BAD_JSON", "Expected a JSON array of objects.", hint="Wrap the items in [ ... ].")


def read_records_file(path: Path, list_keys: tuple[str, ...] = ("judgments", "items", "results")) -> list[Any]:
    path = Path(path)
    if not path.exists():
        raise FtmError("NO_FILE", f"File not found: {path}", hint="Save the results to a file and pass its path.")
    return parse_records_text(path.read_text(encoding="utf-8-sig"), list_keys)


def _coin(seed: int, round: int, item_id: str) -> bool:
    """True when the candidate goes in slot A. Deterministic across runs and platforms."""
    digest = hashlib.sha256(f"{seed}:{round}:{item_id}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big")).random() < 0.5


def _champion_round(pp: ProjectPaths, round: int) -> int | None:
    champ = Project.load(pp).champion_round
    return None if champ is None or champ == round or round == 0 else int(champ)


# ---- packets --------------------------------------------------------------------------------


def build_items(candidate: list[dict[str, Any]], champion: dict[str, dict[str, Any]] | None,
                spec: Any, round: int, seed: int) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Packet items + key entries (pure). `champion` maps id -> champion output row, or None."""
    rubric = rubric_axes(spec)
    task, prefs = spec_get(spec, "task", ""), spec_get(spec, "preferences", "")
    items, key = [], {}
    for row in candidate:
        item_id = str(row.get("id"))
        champ_row = (champion or {}).get(item_id)
        item: dict[str, Any] = {"id": item_id, "input": render_input(row.get("input")),
                                "reference": row.get("reference") or ""}
        if champ_row is None:
            item["A"] = row.get("output") or ""
            item["checks"] = row.get("checks") or {}
            key[item_id] = {"A": "candidate", "B": None}
        else:
            cand_first = _coin(seed, round, item_id)
            a, b = (row, champ_row) if cand_first else (champ_row, row)
            item["A"], item["B"] = a.get("output") or "", b.get("output") or ""
            item["checks"] = {"A": a.get("checks") or {}, "B": b.get("checks") or {}}
            key[item_id] = {"A": "candidate" if cand_first else "champion",
                            "B": "champion" if cand_first else "candidate"}
        item.update({"task": task, "preferences": prefs, "rubric": rubric})
        items.append(item)
    return items, key


def judge_instruction(spec: Any, pairwise: bool, packet: str | None = None) -> str:
    """The prompt for one judge agent (it never sees key.json)."""
    axes = rubric_axes(spec)
    ids = ", ".join(a["id"] for a in axes) or "(none)"
    where = f"the JSONL packet at {packet}" if packet else "the JSONL packet file you were given"
    shape = ('{"id": "<item id>", "scores_A": {<axis>: 1-5}, "scores_B": {<axis>: 1-5}, '
             '"preference": "A" | "B" | "tie", "evidence": "<short why for any score below 5>"}'
             if pairwise else
             '{"id": "<item id>", "scores_A": {<axis>: 1-5}, "evidence": "<short why for any score below 5>"}')
    lines = [
        (f"You are an impartial judge. Read {where}. Each line is one item: the user's input, a "
         "reference answer (a guide, not the only correct answer; may be empty), "
         + ("two anonymous outputs A and B" if pairwise else "the model output A")
         + ", deterministic check results, the task, the user's preferences and the rubric."),
        (f"Score {'both outputs' if pairwise else 'the output'} on every rubric axis ({ids}) with an "
         "integer 1-5, using the axis anchors. Judge substance against the task and preferences; "
         "ignore output order and length for its own sake; failed checks are facts, weigh them."),
    ]
    if pairwise:
        lines.append("Then give `preference`: the better output overall (A, B or tie). Decide "
                     "independently per item; A/B positions are randomised.")
    lines.append("Reply with ONLY a JSON array, one object per item, every item id exactly once, no prose:")
    lines.append(f"[{shape}, ...]")
    lines.append("Keep evidence under 200 characters and paraphrase; do not copy the input.")
    lines.append("Copy each item's id exactly from its own line; ids need not be consecutive. Read every line "
                 "to the end (some are long) and answer every item.")
    return "\n".join(lines)


def make_packets(pp: ProjectPaths, spec: Any, round: int, batch_size: int = defaults.JUDGE_BATCH_SIZE,
                 seed: int = defaults.SEED) -> dict[str, Any]:
    """Write judge/packet-K.jsonl (K = 1..) and judge/key.json for `round` (§10)."""
    if batch_size < 1:
        raise FtmError("BAD_ARGS", "batch_size must be >= 1.", hint="Use the default (10).")
    rd = pp.round_dir(round)
    outputs_path = rd / "eval" / "outputs.jsonl"
    if not outputs_path.exists():
        raise FtmError("NO_EVAL", f"Round {round} has no eval/outputs.jsonl.",
                       hint="Run `ftm eval` for this round first.", next_actions=["ftm next"])
    candidate = [r for r in read_jsonl(outputs_path) if isinstance(r, dict)]
    if not candidate:
        raise FtmError("NO_EVAL", f"Round {round} eval/outputs.jsonl is empty.",
                       hint="The eval job produced no outputs; re-run `ftm eval` and check its log.")
    champ_round = _champion_round(pp, round)
    champion = None
    if champ_round is not None:
        champ_path = pp.round_dir(champ_round) / "eval" / "outputs.jsonl"
        if not champ_path.exists():
            raise FtmError("NO_CHAMPION_OUTPUTS", f"Champion round {champ_round} has no eval/outputs.jsonl.",
                           hint="The champion's eval outputs were deleted; restore them, or re-run the "
                                "champion's eval, before pairwise judging.")
        champion = {str(r.get("id")): r for r in read_jsonl(champ_path) if isinstance(r, dict)}
        if any(str(r.get("id")) not in champion for r in candidate):
            # items the champion never saw because it was evaluated on another exam: refuse, as decide would
            from .data import assert_same_exam
            assert_same_exam(pp, round, champ_round)

    items, key_items = build_items(candidate, champion, spec, round, seed)
    judge_dir = rd / "judge"
    judge_dir.mkdir(parents=True, exist_ok=True)
    for old in judge_dir.glob("packet-*.jsonl"):
        old.unlink()
    packets, assignments = [], []
    for k, start in enumerate(range(0, len(items), batch_size), 1):
        chunk = items[start:start + batch_size]
        path = judge_dir / f"packet-{k}.jsonl"
        write_jsonl(path, chunk)
        for it in chunk:
            key_items[it["id"]]["packet"] = k
        pairwise = any("B" in it for it in chunk)
        packets.append(str(path))
        assignments.append({"packet": str(path), "n": len(chunk), "pairwise": pairwise,
                            "save_result_as": str(judge_dir / f"result-{k}.json"),
                            "instruction": judge_instruction(spec, pairwise, str(path))})
    pairwise_any = any(v["B"] for v in key_items.values())
    write_json(judge_dir / "key.json", {"round": round, "champion_round": champ_round, "seed": seed,
                                        "batch_size": batch_size, "created": now_iso(),
                                        "packets": [Path(p).name for p in packets], "items": key_items})
    return {"round": round, "champion_round": champ_round, "pairwise": pairwise_any,
            "n_items": len(items), "packets": packets, "assignments": assignments,
            "instruction": judge_instruction(spec, pairwise_any),
            "missing_champion_outputs": sorted(i for i, v in key_items.items() if champion and not v["B"])}


# ---- recording ------------------------------------------------------------------------------


def _check_scores(scores: Any, axis_ids: list[str], label: str) -> tuple[dict[str, float] | None, list[str]]:
    if not isinstance(scores, dict):
        return None, [f"{label} must be an object of rubric axis -> 1-5"]
    problems, clean = [], {}
    for axis in axis_ids:
        if axis not in scores:
            problems.append(f"{label} is missing rubric axis '{axis}'")
            continue
        v = scores[axis]
        if isinstance(v, str) and v.strip().replace(".", "", 1).isdigit():
            v = float(v)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 1 <= v <= 5:
            problems.append(f"{label}.{axis} = {v!r} is not a number from 1 to 5")
            continue
        clean[axis] = int(v) if float(v).is_integer() else float(v)
    extra = sorted(set(scores) - set(axis_ids))
    if extra and axis_ids:
        problems.append(f"{label} has unknown rubric axes {extra} (valid: {axis_ids})")
    return (clean if not problems else None), problems


def validate_judgments(rows: list[Any], key_items: dict[str, dict[str, Any]],
                       axis_ids: list[str]) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Validate raw judge rows against the key (pure). Returns ({id: judgment row}, problems)."""
    valid: dict[str, dict[str, Any]] = {}
    problems: list[str] = []
    seen: set[str] = set()
    for n, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            problems.append(f"entry {n}: not a JSON object")
            continue
        item_id = str(row.get("id", "")).strip()
        if not item_id:
            problems.append(f"entry {n}: missing id")
            continue
        if item_id not in key_items:
            problems.append(f"id {item_id}: not in this round's packets")
            continue
        if item_id in seen:
            problems.append(f"id {item_id}: judged twice in this file")
            valid.pop(item_id, None)
            continue
        seen.add(item_id)
        slots = key_items[item_id]
        errs: list[str] = []
        scores_a, e = _check_scores(row.get("scores_A"), axis_ids, "scores_A")
        errs += e
        scores_b, pref = None, None
        if slots.get("B"):
            scores_b, e = _check_scores(row.get("scores_B"), axis_ids, "scores_B")
            errs += e
            pref = PREFERENCES.get(str(row.get("preference", "")).strip().lower())
            if pref is None:
                errs.append(f"preference {row.get('preference')!r} must be A, B or tie")
        if errs:
            problems += [f"id {item_id}: {x}" for x in errs]
            continue
        by_slot = {"A": scores_a, "B": scores_b}
        role = {"A": slots["A"], "B": slots.get("B"), "tie": "tie"}
        cand_slot = "A" if slots["A"] == "candidate" else "B"
        champ_slot = "B" if cand_slot == "A" else "A"
        valid[item_id] = {
            "id": item_id,
            "candidate_scores": by_slot[cand_slot],
            "champion_scores": by_slot[champ_slot] if slots.get("B") else None,
            "preference": role[pref] if pref else None,
            # the text still says A/B: keep it, prefixed with this item's mapping (never remapped by guesswork)
            "evidence": unblind_evidence(row.get("evidence"), slots),
        }
    return valid, problems


def _listing(things: list[str]) -> str:
    shown = things[:MAX_LISTED_PROBLEMS]
    more = len(things) - len(shown)
    return "; ".join(shown) + (f"; ... and {more} more" if more > 0 else "")


def record_judgments(pp: ProjectPaths, spec: Any, round: int, file: Path,
                     allow_partial: bool = False) -> dict[str, Any]:
    """Validate a judge result file, map A/B back and merge into judge/judgments.jsonl.

    Valid rows are always saved (so fixing a few bad rows and recording again is safe).
    Raises FtmError(BAD_JUDGMENTS) listing invalid rows unless allow_partial. Items not judged
    yet are returned in `missing` (`complete` is False) so packets can be recorded one by one;
    with allow_partial the round counts as complete anyway.
    """
    judge_dir = pp.round_dir(round) / "judge"
    key = read_json(judge_dir / "key.json")
    if not key:
        raise FtmError("NO_PACKETS", f"Round {round} has no judge/key.json.",
                       hint="Run `ftm judge packet` first; judgments are matched against its key.")
    key_items: dict[str, dict[str, Any]] = key.get("items") or {}
    rows = read_records_file(Path(file))
    if not rows:
        raise FtmError("BAD_JUDGMENTS", f"{file} contains no judgments.",
                       hint="Save the judge agent's JSON array reply to the file and record it again.")
    axis_ids = [a["id"] for a in rubric_axes(spec)]
    valid, problems = validate_judgments(rows, key_items, axis_ids)

    path = judge_dir / "judgments.jsonl"
    merged = {str(r.get("id")): r for r in read_jsonl(path) if isinstance(r, dict) and str(r.get("id")) in key_items}
    merged.update(valid)
    ordered = [merged[i] for i in key_items if i in merged]
    if valid:
        write_jsonl(path, ordered)
    missing = [i for i in key_items if i not in merged]
    by_packet: dict[str, int] = {}
    for i in missing:
        name = f"packet-{key_items[i].get('packet', '?')}.jsonl"
        by_packet[name] = by_packet.get(name, 0) + 1
    report = {"round": round, "file": str(file), "recorded": len(valid), "total_judged": len(ordered),
              "n_items": len(key_items), "missing": missing, "missing_by_packet": by_packet,
              "invalid": problems, "complete": not missing or allow_partial, "partial": bool(missing),
              "judgments": str(path)}
    if problems and not allow_partial:
        raise FtmError("BAD_JUDGMENTS",
                       f"{len(problems)} problem(s) in {Path(file).name} ({len(valid)} valid judgment(s) saved): "
                       f"{_listing(problems)}",
                       hint="Ask the judge to redo just those items in the required format (rubric ids "
                            f"{axis_ids}, scores 1-5, preference A|B|tie), then record that file; "
                            "or pass --allow-partial to skip them.",
                       retryable=True)
    return report
