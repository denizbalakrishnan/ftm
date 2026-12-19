"""Data records, import, golden set and per-round training data (ARCHITECTURE §8).

Pure helpers (`normalize_record`, `dedupe_key`, `jaccard`, `select_golden`, ...) are separated
from the I/O entry points (`add_data`, `freeze_golden`, `extend_golden`, `load_golden`,
`build_round_data`, `data_stats`), which all take a `ProjectPaths` and return plain dicts.
"""

from __future__ import annotations

import builtins
import csv
import io
import itertools
import json
import math
import random
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from . import defaults
from .chatml import IM_END, IM_START, render_prompt
from .paths import ProjectPaths, round_name
from .spec import Spec, validate_json_schema
from .util import FtmError, now_iso, read_json, read_jsonl, sha256_file, sha256_text, write_json, write_jsonl

SOURCES = ("real", "synthetic", "feedback")
GOLDEN_SOURCES = ("real", "synthetic")  # never feedback
ID_PREFIX = {"real": "real", "synthetic": "syn", "feedback": "fb"}
INPUT_SUFFIXES = (".jsonl", ".ndjson", ".json", ".csv")
ROLES = ("system", "user", "assistant")
SPECIAL_TOKENS = (IM_START, IM_END)
ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,79}$")
THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)
SHAREGPT_ROLES = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant",
                  "model": "assistant", "system": "system"}
MAX_LISTED = 50  # cap on per-row problems listed in a report


# =====================================================================================
# Pure helpers
# =====================================================================================
def strip_think(text: str) -> str:
    """Remove `<think>...</think>` blocks (and a reasoning prefix ending in a stray `</think>`)."""
    text = THINK_RE.sub("", text)
    if "</think>" in text:  # HF semantics: everything before the last </think> is reasoning
        text = text.split("</think>")[-1]
    if "<think>" in text:
        raise ValueError("unclosed <think> block in assistant content")
    return text.strip()


def _as_text(value: Any) -> str | None:
    """Message content as text: strings as-is, text-part lists joined, other JSON serialised."""
    if isinstance(value, str):
        return value
    if value is None:
        return None
    if isinstance(value, list) and value and all(
        isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str) for p in value
    ):
        return "".join(p["text"] for p in value)
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (int, float, bool)):
        return json.dumps(value)
    return None


def _messages_from(obj: dict[str, Any]) -> list[Any] | str:
    """Extract a raw message list from any accepted row shape, or a reason string."""
    if "messages" in obj:
        msgs = obj["messages"]
        return msgs if isinstance(msgs, list) else "`messages` must be a list"
    if "conversations" in obj:
        conv = obj["conversations"]
        if not isinstance(conv, list):
            return "`conversations` must be a list"
        out = []
        for m in conv:
            if isinstance(m, dict) and "from" in m:
                out.append({"role": SHAREGPT_ROLES.get(str(m.get("from")).lower(), str(m.get("from"))),
                            "content": m.get("value")})
            else:
                out.append(m)
        return out
    pairs = (("prompt", "completion"), ("instruction", "output"), ("input", "output"))
    for in_key, out_key in pairs:
        if in_key in obj and out_key in obj:
            break
    else:
        return ("unrecognised row: expected `messages`, `prompt`+`completion`, `input`+`output` "
                "or `instruction`+`output`")
    msgs: list[Any] = []
    system = obj.get("system")
    if system not in (None, ""):
        msgs.append({"role": "system", "content": system})
    prompt = obj[in_key]
    if in_key == "instruction":
        extra = _as_text(obj.get("input")) or ""
        base = _as_text(prompt) or ""
        prompt = base + ("\n\n" + extra if extra.strip() else "")
    if isinstance(prompt, list) and all(isinstance(m, dict) and "role" in m for m in prompt):
        msgs.extend(prompt)
    else:
        msgs.append({"role": "user", "content": prompt})
    completion = obj[out_key]
    if isinstance(completion, list) and all(isinstance(m, dict) and "role" in m for m in completion):
        msgs.extend(completion)
    else:
        msgs.append({"role": "assistant", "content": completion})
    return msgs


def normalize_record(obj: Any, source: str, default_system: str | None = None) -> dict[str, Any] | str:
    """Normalise one input row to the records schema, or return the reason it is invalid.

    Accepts records (`messages`), ShareGPT (`conversations`), `prompt`/`completion`,
    `input`/`output` and Alpaca `instruction`/`input`/`output` rows. Content is stripped,
    line endings normalised, `<think>` blocks removed from assistant turns.
    """
    if source not in SOURCES:
        return f"unknown source {source!r}"
    if not isinstance(obj, dict):
        return "row is not a JSON object"
    raw = _messages_from(obj)
    if isinstance(raw, str):
        return raw
    if not raw:
        return "no messages"
    messages: list[dict[str, str]] = []
    for i, m in enumerate(raw):
        if not isinstance(m, dict):
            return f"message {i} is not an object"
        role = m.get("role")
        if role not in ROLES:
            return f"message {i} has role {role!r}; allowed: system, user, assistant"
        content = _as_text(m.get("content"))
        if content is None:
            return f"message {i} ({role}) has no text content"
        content = content.replace("\r\n", "\n").replace("\r", "\n")
        if role == "assistant":
            try:
                content = strip_think(content)
            except ValueError as e:
                return f"message {i}: {e}"
        content = content.strip()
        if not content:
            return f"message {i} ({role}) is empty"
        for tok in SPECIAL_TOKENS:
            if tok in content:
                return f"message {i} ({role}) contains the special token {tok}"
        messages.append({"role": role, "content": content})

    roles = [m["role"] for m in messages]
    if "system" in roles[1:]:
        return "a system message is only allowed as the first message"
    convo = roles[1:] if roles[0] == "system" else roles
    if not convo or convo[0] != "user":
        return "the first non-system message must be from the user"
    if convo[-1] != "assistant":
        return "the last message must be the assistant answer (the training target)"
    for a, b in itertools.pairwise(convo):
        if a == b:
            return f"two consecutive {a} messages; merge them or alternate user/assistant"
    if default_system and roles[0] != "system":
        messages.insert(0, {"role": "system", "content": default_system.strip()})

    meta = dict(obj["meta"]) if isinstance(obj.get("meta"), dict) else {}
    tags = meta.get("tags", obj.get("tags"))
    if tags is not None:
        meta["tags"] = [str(t) for t in tags] if isinstance(tags, list) else [str(tags)]
    rid = obj.get("id")
    return {
        "id": rid if isinstance(rid, str) and ID_RE.match(rid) else None,
        "messages": messages,
        "source": source,
        "meta": meta,
    }


def user_text(messages: list[dict[str, Any]]) -> str:
    return "\n".join(m["content"] for m in messages if m.get("role") == "user")


def _norm_text(text: str) -> str:
    return " ".join(text.lower().split())


def dedupe_key(messages: list[dict[str, Any]]) -> str:
    """sha256 of the lower-cased, whitespace-collapsed concatenated user content."""
    return sha256_text(_norm_text(user_text(messages)))


_NGRAM_WORD_RE = re.compile(r"\w+", re.UNICODE)


def words_of(text: str) -> list[str]:
    """Lower-cased word tokens without punctuation (as decide.forbidden_ngrams), so `order,` == `order`."""
    return _NGRAM_WORD_RE.findall((text or "").lower())


def _ngrams(words: list[str], n: int) -> set[tuple[str, ...]]:
    if not words:
        return set()
    if len(words) < n:
        return {tuple(words)}
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def word_ngrams(text: str, n: int = defaults.NGRAM) -> set[tuple[str, ...]]:
    return _ngrams(words_of(text), n)


def near_golden_n(n_words: int, n: int = defaults.NGRAM) -> int:
    """n-gram size for comparing against a golden input of `n_words` words: NGRAM normally; for short
    inputs word bigrams (3..NGRAM-1 words) or single words (1-2), so near-copies of short inputs match."""
    return n if n_words >= n else (2 if n_words >= 3 else 1)


def jaccard(a: set[Any], b: set[Any]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def split_record(row: dict[str, Any]) -> tuple[list[dict[str, Any]], str]:
    """(prompt messages, reference answer) for evaluation of a record."""
    msgs = row["messages"]
    return msgs[:-1], msgs[-1]["content"]


def approx_tokens(text: str) -> int:
    return math.ceil(len(text) / defaults.APPROX_CHARS_PER_TOKEN)


def percentile(values: list[int], q: float) -> int:
    """Nearest-rank percentile (q in 0-100) of a non-empty list."""
    s = sorted(values)
    k = max(1, math.ceil(q / 100 * len(s)))
    return s[min(k, len(s)) - 1]


def target_problems(row: dict[str, Any], spec: Spec | None) -> str | None:
    """For JSON tasks: why the assistant target is not a valid training/eval target, if it is not."""
    if spec is None or spec.output_format != "json":
        return None
    target = row["messages"][-1]["content"]
    try:
        obj = json.loads(target)
    except json.JSONDecodeError:
        return "invalid_json_target"
    if spec.json_schema and validate_json_schema(obj, spec.json_schema):
        return "schema_mismatch"
    return None


def _largest_remainder(sizes: dict[str, int], k: int) -> dict[str, int]:
    total = sum(sizes.values())
    if total == 0 or k <= 0:
        return {f: 0 for f in sizes}
    exact = {f: k * n / total for f, n in sizes.items()}
    quota = {f: min(sizes[f], int(exact[f])) for f in sizes}
    left = k - sum(quota.values())
    for f in sorted(sizes, key=lambda f: (-(exact[f] - int(exact[f])), f)):
        if left <= 0:
            break
        if quota[f] < sizes[f]:
            quota[f] += 1
            left -= 1
    while left > 0:  # only reachable through capping; fill wherever room remains
        for f in sorted(sizes):
            if left > 0 and quota[f] < sizes[f]:
                quota[f] += 1
                left -= 1
    return quota


def _stratified(rows: list[dict[str, Any]], k: int, rng: random.Random) -> list[dict[str, Any]]:
    by_file: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in sorted(rows, key=lambda r: (r["_file"], r["id"])):
        by_file[r["_file"]].append(r)
    quota = _largest_remainder({f: len(v) for f, v in by_file.items()}, k)
    chosen: list[dict[str, Any]] = []
    for f in sorted(by_file):
        group = by_file[f]
        rng.shuffle(group)
        chosen.extend(group[:quota[f]])
    return chosen


def select_golden(rows: list[dict[str, Any]], size: int, seed: int = defaults.SEED,
                  real_share: float = defaults.GOLDEN_REAL_SHARE) -> list[dict[str, Any]]:
    """Pick `size` rows: up to `real_share` real (stratified by file), filled with synthetic,
    topped up with real when synthetic runs short. Rows need `id`, `source` and `_file`."""
    rng = random.Random(seed)
    real = [r for r in rows if r["source"] == "real"]
    syn = [r for r in rows if r["source"] == "synthetic"]
    size = min(size, len(real) + len(syn))
    real_quota = min(len(real), round(size * real_share))
    syn_quota = min(len(syn), size - real_quota)
    real_quota = min(len(real), size - syn_quota)
    return _stratified(real, real_quota, rng) + _stratified(syn, syn_quota, rng)


def _public(row: dict[str, Any]) -> dict[str, Any]:
    return {k: row[k] for k in ("id", "messages", "source", "meta") if k in row}


# =====================================================================================
# Reading files
# =====================================================================================
def _read_input_file(path: Path) -> Iterator[tuple[int | None, Any]]:
    """Yield (line, obj) per row; obj is a str reason when the row cannot be parsed.

    The whole file is decoded before any row is yielded, so a file that is not UTF-8 (e.g. an
    Excel "CSV (Comma delimited)" export in cp1252) contributes no rows at all instead of being
    half-imported up to the first undecodable byte.
    """
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as e:
        line = raw[:e.start].count(b"\n") + 1
        yield line, (f"file is not UTF-8 text (undecodable byte at line {line}); nothing was imported "
                     "from it. Re-save it as UTF-8 (Excel: 'CSV UTF-8') and add it again")
        return
    suffix = path.suffix.lower()
    if suffix == ".csv":
        yield from _read_csv(text)
    elif suffix == ".json":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            yield e.lineno, f"invalid JSON file ({e.msg}); use one JSON object per line (.jsonl) instead"
            return
        items = data if isinstance(data, list) else [data]
        for i, item in enumerate(items, 1):
            yield i, item
    else:
        # Universal newlines only (\n, \r\n, \r): str.splitlines() would also split on U+2028 etc.,
        # which json.dumps(ensure_ascii=False) leaves unescaped inside valid JSON strings.
        for i, line in enumerate(io.StringIO(text, newline=None), 1):
            if not line.strip():
                continue
            try:
                yield i, json.loads(line)
            except json.JSONDecodeError as e:
                yield i, f"invalid JSON ({e.msg} at column {e.colno})"


def _read_csv(text: str) -> Iterator[tuple[int | None, Any]]:
    reader = csv.DictReader(io.StringIO(text, newline=""))
    cols = {(c or "").strip().lower(): c for c in (reader.fieldnames or [])}
    in_col = cols.get("input") or cols.get("prompt")
    out_col = cols.get("output") or cols.get("completion")
    if not in_col or not out_col:
        yield 1, (f"CSV needs `input` and `output` columns, found {list(cols)}")
        return
    sys_col = cols.get("system")
    try:
        for row in reader:
            obj: dict[str, Any] = {"input": row.get(in_col) or "", "output": row.get(out_col) or ""}
            if sys_col and row.get(sys_col):
                obj["system"] = row[sys_col]
            yield reader.line_num, obj
    except csv.Error as e:
        yield reader.line_num, f"malformed CSV ({e}); rows after this line were not read"


def _collect_input_files(src: Path) -> tuple[list[Path], list[str]]:
    if not src.exists():
        raise FtmError("NO_DATA_FILES", f"Data path not found: {src}",
                       hint="Pass an existing .jsonl/.csv/.json file or a folder containing them.")
    if src.is_file():
        if src.suffix.lower() not in INPUT_SUFFIXES:
            raise FtmError("BAD_DATA_FORMAT", f"Unsupported file type {src.suffix!r}: {src.name}",
                           hint="Use JSONL (records, prompt/completion or input/output), CSV with "
                                "input,output columns, or a JSON array.")
        return [src], []
    files, skipped = [], []
    for p in sorted(src.rglob("*")):
        if not p.is_file() or any(part.startswith(".") for part in p.relative_to(src).parts):
            continue
        (files if p.suffix.lower() in INPUT_SUFFIXES else skipped).append(p)
    if not files:
        raise FtmError("NO_DATA_FILES", f"No .jsonl/.csv/.json files in {src}",
                       hint="Put the data files in the folder (sub-folders are scanned too) and retry.")
    return files, [str(p) for p in skipped]


def _iter_data_files(pp: ProjectPaths) -> Iterator[tuple[str, Path]]:
    for source in SOURCES:
        d = pp.source_dir(source)
        if d.is_dir():
            for p in sorted(d.glob("*.jsonl")):
                yield source, p


def _load_data_rows(pp: ProjectPaths) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """All stored rows as normalised records (+ `_file`, `_line`), and the invalid ones."""
    rows: list[dict[str, Any]] = []
    invalid: list[dict[str, Any]] = []
    for source, path in _iter_data_files(pp):
        rel = f"{source}/{path.name}"
        for line, obj in _read_input_file(path):
            rec = normalize_record(obj, source) if not isinstance(obj, str) else obj
            if isinstance(rec, str):
                invalid.append({"file": rel, "line": line, "reason": rec})
                continue
            if rec["id"] is None:
                invalid.append({"file": rel, "line": line, "reason": "missing or malformed id"})
                continue
            rec["_file"], rec["_line"] = rel, line
            rows.append(rec)
    return rows, invalid


# =====================================================================================
# add
# =====================================================================================
def _slug(stem: str) -> str:
    s = re.sub(r"[^a-z0-9_]+", "-", stem.lower()).strip("-_")
    return (s or "data")[:40]


def add_data(pp: ProjectPaths, spec: Spec | None, src: Path | str, source: str,
             round: int | None = None) -> dict[str, Any]:
    """Import a file or folder into `data/<source>/<stem>.jsonl` (ARCHITECTURE §8).

    Rows are normalised, validated and deduplicated against everything already stored (all
    sources and the golden set). Invalid rows and duplicates are reported with file and line.
    Raises `BAD_DATA` when nothing valid could be imported from rows that were all invalid.
    """
    pp.source_dir(source)  # validates the source name
    src = Path(src)
    files, skipped = _collect_input_files(src)

    existing_rows, _ = _load_data_rows(pp)
    golden_rows = read_golden_rows(pp)  # core and extension items
    key_owner: dict[str, str] = {}
    ids: set[str] = set()
    for r in existing_rows:
        key_owner.setdefault(dedupe_key(r["messages"]), r["id"])
        ids.add(r["id"])
    for g in golden_rows:
        if isinstance(g.get("messages"), list):
            where = "" if g.get("golden_set") == "core" else f"{g.get('golden_set')}:"
            key_owner[dedupe_key(g["messages"])] = f"golden:{where}{g.get('id')}"
            ids.add(str(g.get("id")))

    prefix = ID_PREFIX[source]
    counters: dict[str, int] = defaultdict(int)

    def new_id(tag: str) -> str:
        while True:
            counters[tag] += 1
            cand = f"{prefix}-{tag}-{counters[tag]:04d}"
            if cand not in ids:
                return cand

    invalid: list[dict[str, Any]] = []
    duplicates: list[dict[str, Any]] = []
    target_warnings: Counter[str] = Counter()
    per_file: list[dict[str, Any]] = []
    written: list[str] = []
    added = renamed = 0
    new_rows_by_dest: dict[Path, list[dict[str, Any]]] = defaultdict(list)

    for f in files:
        name = str(f.relative_to(src)) if src.is_dir() else f.name
        dest = pp.source_dir(source) / f"{_slug(f.stem)}.jsonl"
        tag = round_name(round) if round is not None else _slug(f.stem)
        stats = {"file": name, "rows": 0, "added": 0, "invalid": 0, "duplicates": 0,
                 "dest": f"{source}/{dest.name}"}
        for line, obj in _read_input_file(f):
            stats["rows"] += 1
            rec = obj if isinstance(obj, str) else normalize_record(obj, source)
            if isinstance(rec, str):
                stats["invalid"] += 1
                invalid.append({"file": name, "line": line, "reason": rec})
                continue
            key = dedupe_key(rec["messages"])
            if key in key_owner:
                stats["duplicates"] += 1
                duplicates.append({"file": name, "line": line, "duplicate_of": key_owner[key]})
                continue
            if rec["id"] is None or rec["id"] in ids:
                renamed += rec["id"] is not None
                rec["id"] = new_id(tag)
            ids.add(rec["id"])
            key_owner[key] = rec["id"]
            rec["meta"].setdefault("origin", name)
            if round is not None:
                rec["meta"]["round"] = round
            problem = target_problems(rec, spec)
            if problem:
                target_warnings[problem] += 1
            new_rows_by_dest[dest].append(rec)
            stats["added"] += 1
            added += 1
        per_file.append(stats)

    for dest, new_rows in new_rows_by_dest.items():
        old = read_jsonl(dest) if dest.exists() else []
        write_jsonl(dest, old + [_public(r) for r in new_rows])
        written.append(str(dest))

    report: dict[str, Any] = {
        "source": source, "round": round, "added": added, "files": per_file,
        "invalid_count": len(invalid), "invalid": invalid[:MAX_LISTED],
        "duplicate_count": len(duplicates), "duplicates": duplicates[:MAX_LISTED],
        "renamed_ids": renamed, "skipped_files": skipped, "written": written, "warnings": [],
    }
    if target_warnings:
        report["warnings"].append(
            f"{sum(target_warnings.values())} added row(s) have assistant targets that are not valid "
            f"for output_format json ({dict(target_warnings)}); they are kept on disk but dropped at "
            "`ftm data build` and are never chosen for the golden set. Fix them at the source and re-add."
        )
    if skipped:
        report["warnings"].append(f"Skipped {len(skipped)} file(s) with unsupported extensions.")
    if added == 0 and not duplicates and invalid:
        first = "; ".join(f"{i['file']}:{i['line']}: {i['reason']}" for i in invalid[:5])
        raise FtmError("BAD_DATA", f"No valid rows in {src} ({len(invalid)} invalid). First problems: {first}",
                       hint="Each row needs a user input and a non-empty assistant answer, e.g. "
                            '{"input": "...", "output": "..."} per line, or CSV with input,output columns.')
    return report


# =====================================================================================
# golden
# =====================================================================================
def _ext_problem(pp: ProjectPaths, tag: str, lock: dict[str, Any], core_sha: str | None) -> str | None:
    """Why extension `tag` cannot be used, or None when its file matches its lock and the core it was built on."""
    path = pp.golden_ext(tag)
    if not path.exists():
        return f"{path.name} is missing but its lock exists"
    if sha256_file(path) != lock.get("sha256"):
        return f"{path.name} was modified after it was frozen"
    if lock.get("parent_golden_sha256") != core_sha:
        return f"{path.name} was built on a different core golden set (the core was re-frozen since)"
    return None


def golden_status(pp: ProjectPaths) -> dict[str, Any]:
    lock = read_json(pp.golden_lock)
    if not lock:
        return {"frozen": False, "intact": None, "count": 0, "extensions": []}
    status = {"frozen": True, "count": lock.get("count", 0), "by_source": lock.get("by_source", {}),
              "frozen_at": lock.get("frozen_at"), "intact": False}
    if pp.golden.exists() and sha256_file(pp.golden) == lock.get("sha256"):
        status["intact"] = True
    else:
        status["problem"] = "golden.jsonl is missing" if not pp.golden.exists() else \
            "golden.jsonl was modified after it was frozen"
    exts = []
    for tag in pp.golden_ext_tags():
        elock = read_json(pp.golden_ext_lock(tag)) or {}
        entry: dict[str, Any] = {"tag": tag, "count": elock.get("count", 0), "intact": True}
        problem = _ext_problem(pp, tag, elock, lock.get("sha256"))
        if problem:
            entry.update(intact=False, problem=problem)
            if status["intact"]:  # the core's own problem is reported first
                status["intact"] = False
                status["problem"] = problem
        exts.append(entry)
    for tag in pp.golden_ext_orphan_tags():  # a deleted lock must not make an extension vanish
        problem = _orphan_problem(pp, tag)
        exts.append({"tag": tag, "count": _count_lines(pp.golden_ext(tag)), "intact": False, "problem": problem})
        if status["intact"]:
            status["intact"] = False
            status["problem"] = problem
    status["extensions"] = sorted(exts, key=lambda e: (int(e["tag"][3:]), e["tag"]))
    return status


def _orphan_problem(pp: ProjectPaths, tag: str) -> str:
    return f"{pp.golden_ext(tag).name} has no lock ({pp.golden_ext_lock(tag).name} is missing)"


def _count_lines(path: Path) -> int:
    try:
        return len(read_jsonl(path))
    except (FtmError, OSError):
        return 0


def _ext_rows_as_stored(pp: ProjectPaths) -> list[dict[str, Any]]:
    """Rows of every extension file, locked or not, unverified: only to keep exam items out of training."""
    rows: list[dict[str, Any]] = []
    for tag in sorted(set(pp.golden_ext_tags()) | set(pp.golden_ext_orphan_tags()), key=lambda t: (int(t[3:]), t)):
        try:
            rows += [{**g, "golden_set": tag} for g in read_jsonl(pp.golden_ext(tag)) if _row_shaped(g)]
        except (FtmError, OSError):
            continue
    return rows


def _row_shaped(g: Any) -> bool:
    msgs = g.get("messages") if isinstance(g, dict) else None
    return isinstance(msgs, list) and all(isinstance(m, dict) and isinstance(m.get("content"), str) for m in msgs)


def golden_versions(pp: ProjectPaths) -> dict[str, str | None]:
    """{"core": sha256, "<tag>": sha256, ...} of the exam as locked now (what an eval runs on)."""
    lock = read_json(pp.golden_lock) or {}
    out: dict[str, str | None] = {"core": lock.get("sha256")}
    for tag in pp.golden_ext_tags():
        out[tag] = (read_json(pp.golden_ext_lock(tag)) or {}).get("sha256")
    return out


def eval_golden_versions(pp: ProjectPaths, round: int, summary: dict[str, Any] | None) -> dict[str, Any]:
    """The exam an eval summary was made on. A summary from before extensions counts as core-only: the
    core sha of its round's data manifest, else the current core lock."""
    versions = (summary or {}).get("golden_versions")
    if isinstance(versions, dict) and versions:
        return dict(versions)
    manifest = read_json(pp.round_dir(round) / "data_manifest.json", default={}) or {}
    core = manifest.get("golden_sha256") or (read_json(pp.golden_lock) or {}).get("sha256")
    return {"core": core}


def eval_summary(pp: ProjectPaths, round: int) -> dict[str, Any]:
    return read_json(pp.round_dir(round) / "eval" / "summary.json", default={}) or {}


def assert_same_exam(pp: ProjectPaths, round: int, champion_round: int) -> None:
    """Refuse (GOLDEN_MISMATCH) to compare two rounds evaluated on different golden sets."""
    cand = eval_golden_versions(pp, round, eval_summary(pp, round))
    champ = eval_golden_versions(pp, champion_round, eval_summary(pp, champion_round))
    if cand == champ:
        return
    now = golden_versions(pp)
    if cand == now:
        steps = ["run `ftm eval --champion` (re-evaluates the champion on the current exam, keeping its old "
                 "eval as eval.prev-*)",
                 "then re-judge this round (`ftm judge packet`, the judges, `ftm judge record`) and decide again"]
    else:
        # `ftm eval` cannot redo the candidate in this state: compare it with the champion's eval on its exam
        cdir = pp.round_dir(champion_round)
        steps = [f"round {round} was evaluated on an older exam and cannot be re-evaluated in this state",
                 f"move {cdir / 'eval'} aside and rename the {cdir.name}/eval.prev-* directory whose summary.json "
                 f"has the same golden_versions as round {round} back to eval",
                 "re-judge if the packets were built on the other eval, decide this round, then run "
                 "`ftm eval --champion`"]
    raise FtmError("GOLDEN_MISMATCH",
                   f"Round {round} and champion round {champion_round} were evaluated on different golden sets "
                   f"({_exam(cand)} vs {_exam(champ)}); their scores are not comparable.",
                   hint="Compare only evals with the same golden_versions: " + "; ".join(steps) + ".",
                   next_actions=["ftm eval --champion"] if cand == now else [])


def _exam(versions: dict[str, Any]) -> str:
    return ", ".join(f"{k} {str(v or '?')[:8]}" for k, v in versions.items())


def load_golden(pp: ProjectPaths, golden_set: str = "all") -> list[dict[str, Any]]:
    """The frozen eval set, verified against its locks (any edit is refused: anti-Goodhart).

    `golden_set` is "all" (core rows, then each extension's), "core" or an extension tag. Every row
    gets `golden_set`: "core" or its tag.
    """
    lock = read_json(pp.golden_lock)
    if not lock:
        raise FtmError("NO_GOLDEN", "The golden eval set has not been frozen yet.",
                       hint="Add data, then run `ftm data freeze-golden`.",
                       next_actions=["ftm data freeze-golden"])
    tags = pp.golden_ext_tags()
    for tag in pp.golden_ext_orphan_tags():
        if golden_set in ("all", tag):
            raise FtmError("GOLDEN_TAMPERED", f"Golden extension {tag}: {_orphan_problem(pp, tag)}.",
                           hint=f"Restore {pp.golden_ext_lock(tag).name} from a backup. To retire the extension "
                                f"on purpose, move {pp.golden_ext(tag).name} out of data/ too (rounds evaluated "
                                "with it become incomparable).")
    if golden_set not in ("all", "core") and golden_set not in tags:
        raise FtmError("BAD_GOLDEN_SET", f"Unknown golden set {golden_set!r}",
                       hint=f"Use all, core or one of the extension tags: {', '.join(tags) or '(none yet)'}.")
    if not pp.golden.exists():
        raise FtmError("GOLDEN_TAMPERED", f"{pp.golden} is missing but its lock exists.",
                       hint="Restore golden.jsonl from a backup, or re-freeze with "
                            "`ftm data freeze-golden --force` (earlier rounds become incomparable).")
    actual = sha256_file(pp.golden)
    if actual != lock.get("sha256"):
        raise FtmError("GOLDEN_TAMPERED",
                       f"golden.jsonl changed after it was frozen (sha256 {actual[:12]} != {str(lock.get('sha256'))[:12]}).",
                       hint="The eval set must never be edited, or scores stop meaning anything. Restore "
                            "the frozen file, or re-freeze with `ftm data freeze-golden --force` "
                            "(earlier rounds become incomparable).")
    rows: list[dict[str, Any]] = []
    if golden_set in ("all", "core"):
        rows += [{**g, "golden_set": "core"} for g in read_jsonl(pp.golden) if isinstance(g, dict)]
    for tag in tags:
        if golden_set not in ("all", tag):
            continue
        problem = _ext_problem(pp, tag, read_json(pp.golden_ext_lock(tag)) or {}, lock.get("sha256"))
        if problem:
            raise FtmError("GOLDEN_TAMPERED", f"Golden extension {tag}: {problem}.",
                           hint=f"Restore {pp.golden_ext(tag).name} from a backup. If it is unusable, move it and "
                                f"{pp.golden_ext_lock(tag).name} out of data/ (rounds evaluated with it become "
                                "incomparable) and add the items again under a new tag.")
        rows += [{**g, "golden_set": tag} for g in read_jsonl(pp.golden_ext(tag)) if isinstance(g, dict)]
    return rows


def read_golden_rows(pp: ProjectPaths) -> list[dict[str, Any]]:
    """Every exam item (core, then extensions) for redaction and display: verified when possible, else
    read as stored. Never use it for scoring; `load_golden` refuses tampered files."""
    try:
        return load_golden(pp)
    except FtmError:
        pass
    try:
        rows = [{**g, "golden_set": "core"} for g in read_jsonl(pp.golden) if isinstance(g, dict)]
    except (FtmError, OSError):
        rows = []
    return rows + _ext_rows_as_stored(pp)


def _golden_ids(pp: ProjectPaths, golden: list[dict[str, Any]]) -> set[str]:
    """Ids of every exam item: from the locks, the rows and every extension file (even one without lock)."""
    ids = set((read_json(pp.golden_lock) or {}).get("ids") or [])
    for tag in pp.golden_ext_tags():
        ids |= set((read_json(pp.golden_ext_lock(tag)) or {}).get("ids") or [])
    return ids | {str(g.get("id")) for g in golden + _ext_rows_as_stored(pp)}


def _trained_rows(pp: ProjectPaths, skip_keys: set[str]) -> list[tuple[str, dict[str, Any]]]:
    """(label, row) of every built rounds/rNNN/train.jsonl, minus inputs in `skip_keys` and `#repN` copies:
    a trained model has seen these rows even if they were removed from data/ since."""
    out: list[tuple[str, dict[str, Any]]] = []
    seen = set(skip_keys)
    if not pp.rounds.is_dir():
        return out
    for path in sorted(pp.rounds.glob("r[0-9][0-9][0-9]/train.jsonl")):
        try:
            rows = read_jsonl(path)
        except (FtmError, OSError):
            continue
        for r in rows:
            if not _row_shaped(r) or "#rep" in str(r.get("id")):
                continue
            key = dedupe_key(r["messages"])
            if key not in seen:
                seen.add(key)
                out.append((f"trained {path.parent.name}/train.jsonl", r))
    return out


def _listing(items: list[str], n: int = 10) -> str:
    return "; ".join(items[:n]) + (f"; ... and {len(items) - n} more" if len(items) > n else "")


def extend_golden(pp: ProjectPaths, spec: Spec | None, src: Path | str, tag: str, dry_run: bool = False,
                  provenance: str | None = None) -> dict[str, Any]:
    """Add exam items as a separately locked extension `data/golden_<tag>.jsonl` (+ `.lock.json`).

    golden.jsonl and its lock are never touched. Each row is {id, messages: [system?, user, assistant],
    source: real|synthetic, meta?}; its answer must satisfy the spec. Refuses invalid rows, ids or inputs
    that already exist (pool rows of every source and file, usage corrections, rows of every built
    train.jsonl, core golden, other extensions, the file itself) and near-copies (word-n-gram Jaccard >= NEAR_GOLDEN_JACCARD) of any of them; pairs from
    NEAR_GOLDEN_WARN_JACCARD up are reported as warnings.
    """
    from .paths import validate_golden_tag
    validate_golden_tag(tag)
    if not read_json(pp.golden_lock):
        raise FtmError("NO_GOLDEN", "The core golden set is not frozen yet, so there is nothing to extend.",
                       hint="Freeze it first with `ftm data freeze-golden`.", next_actions=["ftm data freeze-golden"])
    status = golden_status(pp)
    if not status["intact"]:
        raise FtmError("GOLDEN_TAMPERED", f"The golden set is not intact: {status.get('problem')}.",
                       hint="Restore the frozen files before extending the exam.")
    if pp.golden_ext_lock(tag).exists() or pp.golden_ext(tag).exists():
        raise FtmError("GOLDEN_EXT_EXISTS", f"Golden extension {tag} already exists.",
                       hint="Extensions are frozen like the core set; use the next free tag (e.g. "
                            f"ext{max([int(t[3:]) for t in pp.golden_ext_tags()] + [0]) + 1}).")
    src = Path(src)
    if not src.is_file():
        raise FtmError("NO_DATA_FILES", f"Extension file not found: {src}",
                       hint="Pass a JSONL file with one exam item per line.")

    problems: list[str] = []
    new: list[dict[str, Any]] = []
    for line, obj in _read_input_file(src):
        where = f"line {line}"
        if isinstance(obj, str):
            problems.append(f"{where}: {obj}")
            continue
        if not isinstance(obj, dict) or not isinstance(obj.get("messages"), list):
            problems.append(f"{where}: needs {{id, messages, source}}")
            continue
        source = obj.get("source")
        if source not in GOLDEN_SOURCES:
            problems.append(f"{where}: source must be real or synthetic, got {source!r}")
            continue
        rec = normalize_record(obj, source)
        if isinstance(rec, str):
            problems.append(f"{where}: {rec}")
            continue
        if rec["id"] is None:
            problems.append(f"{where}: missing or malformed id")
            continue
        roles = [m["role"] for m in rec["messages"]]
        if roles not in (["user", "assistant"], ["system", "user", "assistant"]):
            problems.append(f"{where} ({rec['id']}): messages must be [system?, user, assistant]")
            continue
        bad = target_problems(rec, spec)
        if bad:
            problems.append(f"{where} ({rec['id']}): the answer does not satisfy the spec ({bad})")
            continue
        rec["_line"] = line
        new.append(rec)
    if problems or not new:
        raise FtmError("BAD_GOLDEN_EXT",
                       f"{len(problems)} invalid row(s) in {src.name}: {_listing(problems)}" if problems
                       else f"{src.name} contains no exam items.",
                       hint='Each line: {"id": "...", "messages": [{"role": "user", ...}, {"role": "assistant", '
                            '...}], "source": "real" | "synthetic"}; the answer must pass the spec. Nothing was written.')

    pool, _ = _load_data_rows(pp)  # every source and file, rejected rounds' synthetic rows included
    corrections, _ = usage_corrections(pp)  # MCP corrections go into train.jsonl too
    core = load_golden(pp, "core")
    others = [g for g in load_golden(pp) if g["golden_set"] != "core"]
    existing: list[tuple[str, dict[str, Any]]] = (
        [(f"pool {r['_file']}", r) for r in pool] + [("usage correction", r) for r in corrections]
        + [("golden core", g) for g in core] + [(f"golden {g['golden_set']}", g) for g in others])
    existing += _trained_rows(pp, {dedupe_key(r["messages"]) for _, r in existing if isinstance(r.get("messages"), list)})
    owner_id: dict[str, str] = {}
    owner_key: dict[str, str] = {}
    for label, r in existing:
        owner_id.setdefault(str(r.get("id")), label)
        if isinstance(r.get("messages"), list):
            owner_key.setdefault(dedupe_key(r["messages"]), f"{label}:{r.get('id')}")
    for i in (read_json(pp.golden_lock) or {}).get("ids") or []:
        owner_id.setdefault(str(i), "golden core")
    conflicts: list[str] = []
    for r in new:
        rid, key = r["id"], dedupe_key(r["messages"])
        if rid in owner_id:
            conflicts.append(f"{rid}: id already used ({owner_id[rid]})")
        if key in owner_key:
            conflicts.append(f"{rid}: same input as {owner_key[key]}")
        owner_id.setdefault(rid, f"golden {tag}")
        owner_key.setdefault(key, f"golden {tag}:{rid}")

    # Reverse near-copy check: index the NEW items and score everything that exists against them, as
    # `ftm data build` will score every pool row against the exam.
    index = _GoldenIndex(new)
    near: list[dict[str, Any]] = []
    for label, r in existing:
        sim, i = index.max_similarity(user_text(r.get("messages") or []))
        if i is not None and sim >= defaults.NEAR_GOLDEN_WARN_JACCARD:
            near.append({"id": new[i]["id"], "other_id": r.get("id"), "other": label, "jaccard": builtins.round(sim, 3)})
    near.sort(key=lambda p: (-p["jaccard"], str(p["id"]), str(p["other_id"])))
    blocking = [p for p in near if p["jaccard"] >= defaults.NEAR_GOLDEN_JACCARD]
    conflicts += [f"{p['id']}: near-copy of {p['other']}:{p['other_id']} (jaccard {p['jaccard']})" for p in blocking]
    if conflicts:
        raise FtmError("GOLDEN_EXT_CONFLICT",
                       f"{len(conflicts)} conflict(s) with existing data in {src.name}: {_listing(conflicts)}",
                       hint="Exam items must be new: write them blind (never from training rows) and drop or "
                            f"rewrite the listed ones. Inputs at Jaccard >= {defaults.NEAR_GOLDEN_JACCARD} to any "
                            "existing row are refused. Nothing was written.")

    warnings = [f"{p['id']} resembles {p['other']}:{p['other_id']} (jaccard {p['jaccard']})"
                for p in near if p["jaccard"] < defaults.NEAR_GOLDEN_JACCARD]
    by_source = dict(Counter(r["source"] for r in new))
    if not by_source.get("real"):
        warnings.append("The extension has no real items: it measures synthetic inputs only.")
    report: dict[str, Any] = {
        "tag": tag, "count": len(new), "by_source": by_source, "dry_run": dry_run,
        "near_pairs": [p for p in near if p["jaccard"] < defaults.NEAR_GOLDEN_JACCARD],
        "warnings": warnings, "golden": str(pp.golden_ext(tag)), "lock": str(pp.golden_ext_lock(tag)),
        "parent_golden_sha256": (read_json(pp.golden_lock) or {}).get("sha256"),
    }
    if dry_run:
        return report
    write_jsonl(pp.golden_ext(tag), [_public(r) for r in new])
    lock = {
        "tag": tag, "sha256": sha256_file(pp.golden_ext(tag)), "count": len(new),
        "ids": [r["id"] for r in new], "dedupe_keys": sorted({dedupe_key(r["messages"]) for r in new}),
        "by_source": by_source, "parent_golden_sha256": report["parent_golden_sha256"],
        "frozen_at": now_iso(), "provenance": provenance,
    }
    write_json(pp.golden_ext_lock(tag), lock)
    report["sha256"] = lock["sha256"]
    report["golden_versions"] = golden_versions(pp)
    return report


def freeze_golden(pp: ProjectPaths, spec: Spec | None, size: int | None = None, seed: int = defaults.SEED,
                  force: bool = False) -> dict[str, Any]:
    """Freeze the eval set: ~`GOLDEN_SIZE` rows, up to 70% real (stratified by file), rest synthetic.

    Writes `golden.jsonl` and `golden.lock.json` (sha256, ids, dedupe keys). Frozen rows are
    excluded from every future training build. Refuses below `GOLDEN_MIN` eligible rows.
    """
    warnings: list[str] = []
    if pp.golden_lock.exists() and not force:
        raise FtmError("GOLDEN_FROZEN", "The golden set is already frozen.",
                       hint="It stays fixed so rounds are comparable. Use --force only if it is unusable; "
                            "earlier rounds' metrics then become incomparable.")
    if pp.golden_lock.exists() and force:
        warnings.append("Re-froze the golden set: metrics of earlier rounds are not comparable with new ones.")
        if pp.golden_ext_tags():
            warnings.append(f"Golden extensions {', '.join(pp.golden_ext_tags())} were built on the previous core "
                            "and are refused until you move them out of data/ (re-add their items with "
                            "`ftm data extend-golden` under a new tag).")
    target = size if size is not None else defaults.GOLDEN_SIZE
    if target < 1:
        raise FtmError("BAD_SIZE", f"Golden size must be positive, got {target}", hint="Omit --size for the default.")

    rows, invalid = _load_data_rows(pp)
    eligible: list[dict[str, Any]] = []
    seen: set[str] = set()
    bad_targets = 0
    for r in rows:
        if r["source"] not in GOLDEN_SOURCES:
            continue
        key = dedupe_key(r["messages"])
        if key in seen:
            continue
        if target_problems(r, spec):
            bad_targets += 1
            continue
        seen.add(key)
        eligible.append(r)
    if bad_targets:
        warnings.append(f"{bad_targets} row(s) skipped: their reference answer is not valid for the JSON spec.")
    if invalid:
        warnings.append(f"{len(invalid)} invalid row(s) in data files were ignored (see `ftm data stats`).")
    if len(eligible) < defaults.GOLDEN_MIN:
        raise FtmError("NOT_ENOUGH_DATA",
                       f"Only {len(eligible)} eligible real/synthetic row(s); the golden set needs at least "
                       f"{defaults.GOLDEN_MIN}.",
                       hint=f"Add {defaults.GOLDEN_MIN - len(eligible)}+ more rows (real examples preferred, or "
                            "generate synthetic ones) with `ftm data add`, then retry.",
                       next_actions=["ftm data add <file> --source real"])

    chosen = select_golden(eligible, target, seed)
    golden_rows = [_public(r) for r in chosen]
    write_jsonl(pp.golden, golden_rows)
    by_source = dict(Counter(r["source"] for r in chosen))
    by_file = dict(Counter(r["_file"] for r in chosen))
    lock = {
        "sha256": sha256_file(pp.golden), "count": len(chosen), "frozen_at": now_iso(),
        "by_source": by_source, "by_file": by_file, "seed": seed, "requested_size": target,
        "ids": [r["id"] for r in chosen], "keys": sorted({dedupe_key(r["messages"]) for r in chosen}),
    }
    write_json(pp.golden_lock, lock)

    remaining = len(eligible) - len(chosen) + sum(1 for r in rows if r["source"] == "feedback")
    if not by_source.get("real"):
        warnings.append("The golden set has no real rows: scores measure synthetic data only. "
                        "Add real examples and re-freeze before round 1 if you can.")
    if len(chosen) < target:
        warnings.append(f"Golden set has {len(chosen)} rows (target {target}) because data is limited.")
    if remaining < defaults.MIN_TRAIN_ROWS:
        warnings.append(f"Only {remaining} row(s) remain for training; generate at least "
                        f"{defaults.MIN_TRAIN_ROWS - remaining} more before `ftm data build`.")
    return {"count": len(chosen), "by_source": by_source, "by_file": by_file, "sha256": lock["sha256"],
            "remaining_train_rows": remaining, "golden": str(pp.golden), "lock": str(pp.golden_lock),
            "warnings": warnings}


# =====================================================================================
# build
# =====================================================================================
def usage_corrections(pp: ProjectPaths) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Feedback rows from MCP `rate_output` corrections (latest per output), and problems."""
    ratings = read_jsonl(pp.usage_ratings) if pp.usage_ratings.exists() else []
    latest: dict[str, dict[str, Any]] = {}
    for r in ratings:
        if isinstance(r, dict) and isinstance(r.get("correction"), str) and r["correction"].strip():
            latest[str(r.get("output_id"))] = r  # later lines win
    if not latest:
        return [], []
    usage = {str(u.get("id")): u for u in (read_jsonl(pp.usage) if pp.usage.exists() else [])
             if isinstance(u, dict)}
    rows, problems = [], []
    for oid, r in latest.items():
        rid = f"fb-usage-{_slug(oid)}"
        u = usage.get(oid)
        if u is None or not isinstance(u.get("prompt"), str):
            problems.append({"id": rid, "source": "feedback", "file": "usage_ratings.jsonl",
                             "reason": "usage_not_found"})
            continue
        obj: dict[str, Any] = {
            "id": rid, "input": u["prompt"], "output": r["correction"],
            "meta": {"origin": "usage_ratings.jsonl", "output_id": oid, "rating": r.get("rating"),
                     "comment": r.get("comment"), "ts": r.get("ts"), "model": u.get("model"),
                     "tags": ["correction"]},
        }
        if isinstance(u.get("system"), str) and u["system"].strip():
            obj["system"] = u["system"]
        rec = normalize_record(obj, "feedback")
        if isinstance(rec, str):
            problems.append({"id": rid, "source": "feedback", "file": "usage_ratings.jsonl",
                             "reason": f"invalid: {rec}"})
            continue
        rec["_file"], rec["_line"] = "usage_ratings.jsonl", None
        rows.append(rec)
    return rows, problems


class _GoldenIndex:
    """Word-n-gram index of golden user texts for the near-golden filter.

    Tokens are lower-cased words without punctuation. Each golden input is compared at its own n
    (`near_golden_n`: shorter n-grams for inputs under NGRAM words), and the same bag of words in
    any order counts as identical (similarity 1.0).
    """

    def __init__(self, golden: list[dict[str, Any]]):
        self.grams: list[set[tuple[str, ...]]] = []
        self.sizes: list[int] = []
        self.index: dict[tuple[int, tuple[str, ...]], list[int]] = defaultdict(list)
        self.bags: dict[tuple[str, ...], int] = {}
        for i, g in enumerate(golden):
            words = words_of(user_text(g.get("messages", [])))
            size = near_golden_n(len(words))
            grams = _ngrams(words, size)
            self.grams.append(grams)
            self.sizes.append(size)
            for gram in grams:
                self.index[(size, gram)].append(i)
            if words:
                self.bags.setdefault(tuple(sorted(words)), i)

    def max_similarity(self, text: str) -> tuple[float, int | None]:
        words = words_of(text)
        if words and tuple(sorted(words)) in self.bags:
            return 1.0, self.bags[tuple(sorted(words))]
        best, best_i = 0.0, None
        for size in set(self.sizes):
            grams = _ngrams(words, size)
            candidates = {i for gram in grams for i in self.index.get((size, gram), ())}
            for i in candidates:
                s = jaccard(grams, self.grams[i])
                if s > best:
                    best, best_i = s, i
        return best, best_i


def rejected_rounds(pp: ProjectPaths) -> set[int]:
    """Rounds whose decision.json says rejected. Their synthetic rows were the rejected change."""
    out: set[int] = set()
    if not pp.rounds.exists():
        return out
    for d in pp.rounds.glob("r[0-9][0-9][0-9]"):
        dec = read_json(d / "decision.json", default=None)
        if isinstance(dec, dict) and dec.get("accepted") is False:
            out.add(int(d.name[1:]))
    return out


def _row_round(r: dict[str, Any]) -> int | None:
    v = (r.get("meta") or {}).get("round")
    try:
        return int(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def _assemble_pool(pp: ProjectPaths, spec: Spec | None, golden: list[dict[str, Any]],
                   golden_ids: set[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Training pool after every filter, and the dropped rows with reasons.

    Priority on duplicates: feedback (usage corrections first) > real > synthetic.
    Synthetic rows added for a rejected round are left out (`rejected_round`): that data WAS the rejected
    change, and keeping it would make every later round "champion + rejected data + new change" instead of
    one change against the champion. Real and feedback rows are never left out. The rows stay on disk.
    """
    stored, invalid = _load_data_rows(pp)
    rejected = rejected_rounds(pp)
    corrections, correction_problems = usage_corrections(pp)
    order = {"feedback": 0, "real": 1, "synthetic": 2}
    candidates = corrections + sorted(stored, key=lambda r: order[r["source"]])
    dropped: list[dict[str, Any]] = [
        {"id": None, "source": i["file"].split("/")[0], "file": i["file"], "line": i["line"],
         "reason": f"invalid: {i['reason']}"} for i in invalid
    ] + correction_problems

    golden_keys = {dedupe_key(g["messages"]) for g in golden if isinstance(g.get("messages"), list)}
    gindex = _GoldenIndex(golden)
    seen_keys: dict[str, str] = {}
    seen_ids: set[str] = set()
    kept: list[dict[str, Any]] = []
    for r in candidates:
        base = {"id": r["id"], "source": r["source"], "file": r["_file"], "line": r["_line"]}
        key = dedupe_key(r["messages"])
        reason: str | None = None
        if r["id"] in golden_ids:
            reason = "golden"
        elif r["source"] == "synthetic" and _row_round(r) in rejected:
            reason = "rejected_round"
            base["round"] = _row_round(r)
        elif key in golden_keys:
            reason = "golden_duplicate"
        elif key in seen_keys:
            reason = "duplicate"
            base["duplicate_of"] = seen_keys[key]
        elif r["id"] in seen_ids:
            reason = "duplicate_id"
        else:
            reason = target_problems(r, spec)
            if reason is None and golden:
                sim, gi = gindex.max_similarity(user_text(r["messages"]))
                if sim >= defaults.NEAR_GOLDEN_JACCARD:
                    reason = "near_golden"
                    base["similarity"] = round(sim, 3)
                    base["golden_id"] = golden[gi].get("id") if gi is not None else None
        if reason:
            dropped.append({**base, "reason": reason})
            continue
        seen_keys[key] = r["id"]
        seen_ids.add(r["id"])
        kept.append(r)
    return kept, dropped


def build_round_data(pp: ProjectPaths, spec: Spec, round: int,
                     approx_tokens_fn: Callable[[str], int] | None = None,
                     real_repeat: int = 1) -> dict[str, Any]:
    """Write `rounds/rNNN/train.jsonl` + `data_manifest.json` from every non-golden row.

    `real_repeat` (TrainConfig override, 1..5) writes each kept real and feedback row (the user's own
    labels) that many times (copies get ids `<id>#rep2`, ...). It runs after golden, near-golden,
    dedupe and quarantine filtering, so it only upweights the user's labels against synthetic ones; it
    never brings back a dropped row. `unique_rows` (not `rows`) is the number of distinct examples.
    """
    if not isinstance(round, int) or round < 1:
        raise FtmError("BAD_ROUND", f"Training data is built for rounds >= 1, got {round!r}",
                       hint="Round 0 is the untuned baseline (`ftm baseline`); build data for round 1+.")
    golden = load_golden(pp)  # core + extensions: no training row may copy any exam item
    lock = read_json(pp.golden_lock) or {}
    golden_ids = _golden_ids(pp, golden)
    kept, dropped = _assemble_pool(pp, spec, golden, golden_ids)
    if not kept:
        raise FtmError("NO_TRAIN_DATA", "No training rows remain after removing golden, duplicate and "
                       "invalid rows.", hint="Add or generate data with `ftm data add`, then rebuild.",
                       next_actions=["ftm data stats"])

    system = (spec.system_prompt or "").strip()
    injected = 0
    rows: list[dict[str, Any]] = []
    for r in kept:
        msgs = [dict(m) for m in r["messages"]]
        if system and msgs[0]["role"] != "system":
            msgs.insert(0, {"role": "system", "content": system})
            injected += 1
        rows.append({"id": r["id"], "messages": msgs, "source": r["source"], "meta": r.get("meta", {})})
    unique_rows = len(rows)
    repeat = max(1, min(5, int(real_repeat or 1)))
    if repeat > 1:
        # the user's own labels: their real rows and their usage corrections (which replace a real
        # row with the same input at dedupe, so they must weigh at least as much)
        own = [r for r in rows if r["source"] in ("real", "feedback")]
        rows += [{**r, "id": f"{r['id']}#rep{k}"} for k in range(2, repeat + 1) for r in own]

    rdir = pp.round_dir(round)
    train_path = rdir / "train.jsonl"
    write_jsonl(train_path, rows)

    count_tokens = approx_tokens_fn or approx_tokens
    lengths = [int(count_tokens(render_prompt(r["messages"], add_generation_prompt=False))) for r in rows]
    by_source = dict(Counter(r["source"] for r in rows))
    file_of = {r["id"]: r["_file"] for r in kept}
    by_file = dict(Counter(file_of[r["id"].split("#rep")[0]] for r in rows))  # copies count, like `rows`
    dropped_counts = dict(Counter(d["reason"].split(":")[0] for d in dropped))
    warnings: list[str] = []
    if unique_rows < defaults.MIN_TRAIN_ROWS:  # copies add weight, not examples
        warnings.append(f"Only {unique_rows} training rows (< {defaults.MIN_TRAIN_ROWS}); results will be weak. "
                        "Generate more targeted data before training.")
    if not by_source.get("real"):
        warnings.append("No real rows in the training data; quality depends entirely on synthetic data.")
    if dropped_counts.get("near_golden"):
        warnings.append(f"{dropped_counts['near_golden']} row(s) dropped for being near-copies of golden items.")

    manifest = {
        "round": round,
        "created": now_iso(),
        "rows": len(rows),
        "unique_rows": unique_rows,
        "real_repeat": repeat,
        "real_share": builtins.round(by_source.get("real", 0) / len(rows), 3),
        "counts_by_source": by_source,
        "counts_by_file": by_file,
        "system_prompt_injected": injected,
        "dropped_count": len(dropped),
        "dropped_counts": dropped_counts,
        "dropped": dropped,
        "sha256": sha256_file(train_path),
        "golden_sha256": lock.get("sha256"),
        "golden_count": len(golden),
        "golden_versions": golden_versions(pp),
        "token_estimate": {
            "method": "tokenizer" if approx_tokens_fn else f"chars/{defaults.APPROX_CHARS_PER_TOKEN}",
            "p50": percentile(lengths, 50), "p99": percentile(lengths, 99), "max": max(lengths),
            "mean": builtins.round(sum(lengths) / len(lengths), 1), "total": sum(lengths),
        },
        "train_path": str(train_path),
        "warnings": warnings,
    }
    write_json(rdir / "data_manifest.json", manifest)
    manifest["manifest_path"] = str(rdir / "data_manifest.json")
    return manifest


# =====================================================================================
# stats
# =====================================================================================
def data_stats(pp: ProjectPaths) -> dict[str, Any]:
    """Counts by source and file, golden status, training-pool size and warnings."""
    rows, invalid = _load_data_rows(pp)
    by_source = {s: 0 for s in SOURCES}
    by_file: dict[str, int] = {}
    for r in rows:
        by_source[r["source"]] += 1
        by_file[r["_file"]] = by_file.get(r["_file"], 0) + 1
    gstatus = golden_status(pp)
    golden: list[dict[str, Any]] = []
    golden_ids: set[str] = set()
    if gstatus["frozen"] and pp.golden.exists() and sha256_file(pp.golden) == (read_json(pp.golden_lock) or {}).get("sha256"):
        # the intact core plus every extension file (a tampered one still keeps its items out of the pool)
        golden = load_golden(pp, "core") + _ext_rows_as_stored(pp)
        golden_ids = _golden_ids(pp, golden)
    corrections, _ = usage_corrections(pp)
    kept, dropped = _assemble_pool(pp, None, golden, golden_ids)
    pool_by_source = dict(Counter(r["source"] for r in kept))

    warnings: list[str] = []
    if by_source["real"] == 0:
        warnings.append("No real data yet: add examples of your actual inputs and desired outputs "
                        "(`ftm data add <file> --source real`); synthetic-only projects drift off-distribution.")
    if invalid:
        warnings.append(f"{len(invalid)} invalid row(s) in stored data files; they are ignored.")
    if not gstatus["frozen"]:
        eligible = by_source["real"] + by_source["synthetic"]
        if eligible < defaults.GOLDEN_MIN:
            warnings.append(f"Need at least {defaults.GOLDEN_MIN} real/synthetic rows to freeze the golden set "
                            f"(have {eligible}).")
        else:
            warnings.append("Golden set not frozen yet: run `ftm data freeze-golden`.")
    elif not gstatus["intact"]:
        warnings.append(f"Golden set problem: {gstatus.get('problem')}.")
    if len(kept) < defaults.MIN_TRAIN_ROWS:
        warnings.append(f"Training pool has {len(kept)} row(s); at least {defaults.MIN_TRAIN_ROWS} are needed "
                        f"({defaults.RECOMMENDED_TRAIN_ROWS}+ recommended).")
    elif len(kept) < defaults.RECOMMENDED_TRAIN_ROWS:
        warnings.append(f"Training pool has {len(kept)} rows; {defaults.RECOMMENDED_TRAIN_ROWS}+ usually "
                        "train noticeably better.")
    return {
        "by_source": by_source,
        "by_file": by_file,
        "total_rows": len(rows),
        "invalid_count": len(invalid),
        "invalid": invalid[:MAX_LISTED],
        "golden": gstatus,
        "train_pool": {"rows": len(kept), "by_source": pool_by_source,
                       "dropped_counts": dict(Counter(d["reason"].split(":")[0] for d in dropped))},
        "pending_corrections": len(corrections),
        "warnings": warnings,
    }
