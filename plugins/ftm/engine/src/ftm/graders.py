"""Deterministic graders for model outputs (ARCHITECTURE §4 `checks`).

Pure functions only: no I/O, no model calls. `run_checks(spec, output, reference)` grades one
output against every check declared in the spec and returns
`{"checks": {name: bool}, "check_pass": bool, "check_score": float, "details": {name: reason}}`
(`details` only carries reasons for failed checks).

Check names follow `ftm.spec.check_name` (the check's `name`, else its `type`) so acceptance
criteria `check:<name>` resolve; duplicates (rejected by spec validation anyway) get `#2`, `#3`.
When `output_format` is `json` an automatic `no_extra_text` check is appended.
"""

from __future__ import annotations

import dataclasses
import json
import re
from collections import Counter
from typing import Any

from . import defaults
from .spec import check_name, validate_json_schema
from .util import FtmError

CHECK_TYPES = ("json_valid", "json_schema", "max_chars", "regex", "not_regex", "field_match",
               "exact_match", "no_extra_text")
_FENCE_RE = re.compile(r"```[ \t]*(?:json|JSON)?[ \t]*\r?\n(.*?)\r?\n?[ \t]*```", re.DOTALL)
_PATH_SEG_RE = re.compile(r"^([A-Za-z0-9_\-]*)(\[\])?$")
_REGEX_FLAGS = {"i": re.IGNORECASE, "m": re.MULTILINE, "s": re.DOTALL, "x": re.VERBOSE}
_NO_JSON = object()


# ---- spec access (Spec dataclass from ftm.spec, or a plain dict) ----------------
def _as_dict(obj: Any) -> dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return obj
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)}
    return dict(vars(obj))


def _sget(spec: Any, key: str, default: Any = None) -> Any:
    if isinstance(spec, dict):
        value = spec.get(key, default)
    else:
        value = getattr(spec, key, default)
    return default if value is None else value


def _bad_check(message: str) -> FtmError:
    return FtmError("BAD_CHECK", message,
                    hint="Fix the `checks:` list in spec.yaml (see ARCHITECTURE §4 for the check types).")


# ---- check list -------------------------------------------------------------------
def resolved_checks(spec: Any) -> list[tuple[str, dict[str, Any]]]:
    """[(unique_name, check_dict)] for every check the spec implies, validated.

    Raises FtmError(BAD_CHECK) on configuration problems (unknown type, bad regex, missing
    value/pattern/path, json_schema without a schema).
    """
    raw = [{k: v for k, v in _as_dict(c).items() if v is not None}  # None field = "use default"
           for c in (_sget(spec, "checks", []) or [])]
    if str(_sget(spec, "output_format", "text")).lower() == "json" and not any(
            c.get("type") == "no_extra_text" for c in raw):
        raw.append({"type": "no_extra_text"})
    out: list[tuple[str, dict[str, Any]]] = []
    seen: Counter[str] = Counter()
    for i, check in enumerate(raw):
        _validate_check(spec, check, i)
        base = check_name(check)
        seen[base] += 1
        out.append((base if seen[base] == 1 else f"{base}#{seen[base]}", check))
    return out


def check_names(spec: Any) -> list[str]:
    return [name for name, _ in resolved_checks(spec)]


def resolve_check_name(spec: Any, ref: str) -> str | None:
    """The result key for a `check:<ref>` metric: an exact check name, else a unique check of
    type `ref` (e.g. `check:regex` when only one regex check exists), else None."""
    resolved = resolved_checks(spec)
    names = [name for name, _ in resolved]
    if ref in names:
        return ref
    of_type = [name for name, check in resolved if check["type"] == ref]
    return of_type[0] if len(of_type) == 1 else None


def _validate_check(spec: Any, check: dict[str, Any], index: int) -> None:
    ctype = check.get("type")
    where = f"checks[{index}] ({ctype!r})"
    if ctype not in CHECK_TYPES:
        raise _bad_check(f"{where}: unknown check type; expected one of {', '.join(CHECK_TYPES)}")
    if ctype == "max_chars":
        value = check.get("value")
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise _bad_check(f"{where}: needs a positive integer `value`")
    elif ctype in ("regex", "not_regex"):
        pattern = check.get("pattern")
        if not isinstance(pattern, str) or not pattern:
            raise _bad_check(f"{where}: needs a non-empty `pattern`")
        flags = check.get("flags", "") or ""
        if any(f not in _REGEX_FLAGS for f in str(flags)):
            raise _bad_check(f"{where}: `flags` may only contain {''.join(_REGEX_FLAGS)}")
        try:
            re.compile(pattern, _flags(flags))
        except re.error as e:
            raise _bad_check(f"{where}: invalid regex {pattern!r}: {e}") from e
    elif ctype == "field_match":
        path = check.get("path")
        if not isinstance(path, str) or not path:
            raise _bad_check(f"{where}: needs a `path` such as items[].owner")
        _parse_path(path)
        ratio = check.get("min_ratio", defaults.FIELD_MATCH_MIN_RATIO)
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not 0 <= ratio <= 1:
            raise _bad_check(f"{where}: `min_ratio` must be a number in [0, 1]")
    elif ctype == "json_schema":
        schema = check.get("schema", _sget(spec, "json_schema"))
        if not isinstance(schema, dict) or not schema:
            raise _bad_check(f"{where}: no JSON schema; add `json_schema:` to spec.yaml or `schema:` to the check")


def validate_check(spec: Any, check: dict[str, Any], index: int) -> None:
    """Raise FtmError(BAD_CHECK) if one check dict is misconfigured (used by spec validation too)."""
    _validate_check(spec, {k: v for k, v in check.items() if v is not None}, index)


def _flags(flags: str) -> int:
    value = 0
    for f in flags:
        value |= _REGEX_FLAGS[f]
    return value


# ---- JSON extraction ----------------------------------------------------------------
def extract_json(text: str | None) -> tuple[Any, bool]:
    """(parsed, clean). `parsed` is `_NO_JSON` when nothing parses.

    Accepts the whole text (surrounding whitespace ignored) or exactly one fenced code block
    (```json ... ``` or ``` ... ```), even if prose surrounds it. `clean` is True only when the
    whole stripped text is the JSON value (no fences, no prose).
    """
    if text is None:
        return _NO_JSON, False
    stripped = text.strip()
    if stripped:
        try:
            return json.loads(stripped), True
        except json.JSONDecodeError:
            pass
    blocks = _FENCE_RE.findall(text)
    if len(blocks) == 1:
        try:
            return json.loads(blocks[0].strip()), False
        except json.JSONDecodeError:
            pass
    return _NO_JSON, False


def parse_json_output(text: str | None) -> Any:
    """The JSON value in `text` (see extract_json), or None when there is none."""
    parsed, _ = extract_json(text)
    return None if parsed is _NO_JSON else parsed


# ---- field_match ------------------------------------------------------------------
def _parse_path(path: str) -> list[tuple[str, bool]]:
    """'items[].owner' -> [('items', True), ('owner', False)]; '[]' -> [('', True)]."""
    segments: list[tuple[str, bool]] = []
    for seg in path.split("."):
        m = _PATH_SEG_RE.match(seg)
        if not m or (not m.group(1) and not m.group(2)):
            raise _bad_check(f"bad field_match path {path!r}: use keys and [] like items[].owner")
        segments.append((m.group(1), bool(m.group(2))))
    return segments


def extract_path(value: Any, path: str) -> list[Any]:
    """All values reached by `path`; missing keys / wrong types contribute nothing."""
    current = [value]
    for key, expand in _parse_path(path):
        nxt: list[Any] = []
        for v in current:
            if key:
                if not isinstance(v, dict) or key not in v:
                    continue
                v = v[key]
            if expand:
                if isinstance(v, list):
                    nxt.extend(v)
            else:
                nxt.append(v)
        current = nxt
    return current


def normalize_value(v: Any) -> str:
    if isinstance(v, str):
        return " ".join(v.lower().split())
    if isinstance(v, bool) or v is None:
        return json.dumps(v)
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    if isinstance(v, (int, float)):
        return repr(v)
    return json.dumps(v, sort_keys=True, ensure_ascii=False)


def overlap_ratio(got: list[Any], want: list[Any]) -> float:
    """Multiset overlap / max(len): 1.0 only when both bags are equal (two empty bags -> 1.0)."""
    if not got and not want:
        return 1.0
    a, b = Counter(map(normalize_value, got)), Counter(map(normalize_value, want))
    return sum((a & b).values()) / max(len(got), len(want))


# ---- individual graders -------------------------------------------------------------
def _grade(spec: Any, check: dict[str, Any], output: str, reference: str | None,
           parsed: Any, clean: bool) -> tuple[bool, str]:
    ctype = check["type"]
    if ctype == "json_valid":
        return (parsed is not _NO_JSON), "output contains no parseable JSON"
    if ctype == "no_extra_text":
        if parsed is _NO_JSON:
            return False, "output contains no parseable JSON"
        return clean, "text or code fences around the JSON"
    if ctype == "json_schema":
        if parsed is _NO_JSON:
            return False, "output contains no parseable JSON"
        errors = validate_json_schema(parsed, check.get("schema", _sget(spec, "json_schema")))
        return not errors, "; ".join(errors[:3]) + (f" (+{len(errors) - 3} more)" if len(errors) > 3 else "")
    if ctype == "max_chars":
        n = len(output.strip())
        return n <= check["value"], f"{n} chars > {check['value']}"
    if ctype in ("regex", "not_regex"):
        found = re.search(check["pattern"], output, _flags(check.get("flags", "") or "")) is not None
        if ctype == "regex":
            return found, f"pattern {check['pattern']!r} not found"
        return not found, f"forbidden pattern {check['pattern']!r} found"
    if ctype == "field_match":
        ref_parsed, _ = extract_json(reference)
        if ref_parsed is _NO_JSON:
            return False, "reference has no parseable JSON"
        if parsed is _NO_JSON:
            return False, "output contains no parseable JSON"
        got, want = extract_path(parsed, check["path"]), extract_path(ref_parsed, check["path"])
        ratio = overlap_ratio(got, want)
        min_ratio = check.get("min_ratio", defaults.FIELD_MATCH_MIN_RATIO)
        return ratio >= min_ratio, (f"{check['path']}: overlap {ratio:.2f} < {min_ratio} "
                                    f"({len(got)} values vs {len(want)} in reference)")
    if ctype == "exact_match":
        if reference is None:
            return False, "no reference to compare with"
        return output.strip() == reference.strip(), "output differs from the reference"
    raise _bad_check(f"unknown check type {ctype!r}")  # unreachable: validated earlier


def run_checks(spec: Any, output: str, reference: str | None) -> dict[str, Any]:
    output = output or ""
    parsed, clean = extract_json(output)
    checks: dict[str, bool] = {}
    details: dict[str, str] = {}
    for name, check in resolved_checks(spec):
        ok, reason = _grade(spec, check, output, reference, parsed, clean)
        checks[name] = bool(ok)
        if not ok:
            details[name] = reason
    n = len(checks)
    passed = sum(checks.values())
    return {"checks": checks, "check_pass": passed == n,
            "check_score": round(passed / n, 4) if n else 1.0, "details": details}
