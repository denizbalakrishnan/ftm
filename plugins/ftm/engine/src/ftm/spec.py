"""The task spec (ARCHITECTURE §4): dataclass, YAML loading, validation and a JSON-schema subset.

`load_spec(path)` returns a validated `Spec`; every problem is collected and raised at once as a
`SpecError` (an `FtmError` with code `BAD_SPEC`). `validate_json_schema(obj, schema)` is the
small JSON Schema subset the graders use.
"""

from __future__ import annotations

import copy
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from . import defaults
from .paths import NAME_RE
from .util import FtmError, sha256_file

OUTPUT_FORMATS = ("json", "text")
VERIFY_KINDS = ("check", "judge", "human")
BASE_METRICS = ("check_pass_rate", "quality", "score")
CHECK_TYPES = ("json_valid", "json_schema", "max_chars", "regex", "not_regex", "field_match", "exact_match")
JSON_ONLY_CHECKS = ("json_valid", "json_schema", "field_match")
# Keys each check type accepts besides `type` and `name` (typos would otherwise silently use defaults).
CHECK_KEYS: dict[str, tuple[str, ...]] = {
    "json_valid": (), "json_schema": ("schema",), "max_chars": ("value",), "regex": ("pattern", "flags"),
    "not_regex": ("pattern", "flags"), "field_match": ("path", "min_ratio"), "exact_match": (),
}
AUTO_CHECK = "no_extra_text"  # added by ftm.graders for output_format: json (JSON only, no fences/prose)
GENERATION_KEYS = ("temperature", "max_tokens", "num_ctx", "top_p", "top_k")
TARGET_KEYS = ("min_tokens_per_sec",)
MIN_CRITERIA, MAX_CRITERIA = 3, 7
RUBRIC_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")

# JSON Schema subset: keywords that are enforced, and annotation keywords that are allowed but ignored.
SCHEMA_TYPES = ("object", "array", "string", "number", "integer", "boolean", "null")
SCHEMA_ENFORCED = ("type", "properties", "required", "items", "enum", "minItems", "maxItems",
                   "additionalProperties")
SCHEMA_ANNOTATIONS = ("title", "description", "default", "examples", "$schema", "$id", "$comment")

TOP_LEVEL_KEYS = (
    "name", "task", "system_prompt", "input_description", "output_description", "output_format",
    "json_schema", "preferences", "acceptance_criteria", "checks", "rubric", "generation", "targets",
)


class SpecError(FtmError):
    """A spec with one or more problems; `problems` lists every one of them."""

    def __init__(self, problems: list[str], source: str = "spec"):
        self.problems = list(problems)
        bullet = "\n".join(f"- {p}" for p in self.problems)
        super().__init__(
            "BAD_SPEC",
            f"{source} has {len(self.problems)} problem(s):\n{bullet}",
            hint="Fix every listed field in spec.yaml (see the commented template from "
                 "`ftm.spec.SPEC_TEMPLATE`) and run the command again.",
        )


def check_name(check: dict[str, Any]) -> str:
    """The name a check's result is stored under: explicit `name`, else its `type`."""
    return str(check.get("name") or check.get("type") or "")


def _default_generation() -> dict[str, Any]:
    return dict(defaults.DEFAULT_GENERATION)


def _default_targets() -> dict[str, Any]:
    return {"min_tokens_per_sec": defaults.MIN_TOKENS_PER_SEC}


@dataclass
class Spec:
    name: str
    task: str
    system_prompt: str = ""
    input_description: str = ""
    output_description: str = ""
    output_format: str = "text"
    json_schema: dict[str, Any] | None = None
    preferences: str = ""
    acceptance_criteria: list[dict[str, Any]] = field(default_factory=list)
    checks: list[dict[str, Any]] = field(default_factory=list)
    rubric: list[dict[str, Any]] = field(default_factory=list)
    generation: dict[str, Any] = field(default_factory=_default_generation)
    targets: dict[str, Any] = field(default_factory=_default_targets)
    # Problems found while building from raw input (unknown keys, wrong container types).
    _load_problems: list[str] = field(default_factory=list, repr=False, compare=False)

    # ---- construction ---------------------------------------------------------
    @classmethod
    def from_dict(cls, raw: Any) -> Spec:
        """Build a Spec from parsed YAML without raising; problems surface in `validate()`."""
        problems: list[str] = []
        if not isinstance(raw, dict):
            spec = cls(name="", task="")
            spec._load_problems = [f"spec must be a YAML mapping, got {type(raw).__name__}"]
            return spec
        unknown = sorted(set(raw) - set(TOP_LEVEL_KEYS))
        if unknown:
            problems.append(f"unknown top-level key(s) {unknown}; allowed: {list(TOP_LEVEL_KEYS)}")

        def text(key: str) -> str:
            v = raw.get(key)
            if v is None:
                return ""
            if not isinstance(v, str):
                problems.append(f"{key} must be a string")
                return str(v)
            return v.strip()

        def lst(key: str) -> list[dict[str, Any]]:
            v = raw.get(key)
            if v is None:
                return []
            if not isinstance(v, list):
                problems.append(f"{key} must be a list")
                return []
            out = []
            for i, item in enumerate(v):
                if isinstance(item, dict):
                    out.append(dict(item))
                else:
                    problems.append(f"{key}[{i}] must be a mapping")
            return out

        def mapping(key: str, base: dict[str, Any]) -> dict[str, Any]:
            v = raw.get(key)
            if v is None:
                return base
            if not isinstance(v, dict):
                problems.append(f"{key} must be a mapping")
                return base
            return {**base, **v}

        schema = raw.get("json_schema")
        if schema is not None and not isinstance(schema, dict):
            problems.append("json_schema must be a mapping (a JSON Schema object)")
            schema = None
        fmt = raw.get("output_format", "text")
        spec = cls(
            name=str(raw.get("name") or "").strip(),
            task=text("task"),
            system_prompt=text("system_prompt"),
            input_description=text("input_description"),
            output_description=text("output_description"),
            output_format=str(fmt).strip().lower() if fmt is not None else "text",
            json_schema=copy.deepcopy(schema),
            preferences=text("preferences"),
            acceptance_criteria=lst("acceptance_criteria"),
            checks=lst("checks"),
            rubric=lst("rubric"),
            generation=mapping("generation", _default_generation()),
            targets=mapping("targets", _default_targets()),
        )
        spec._load_problems = problems
        return spec

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("_load_problems", None)
        return d

    # ---- convenience ------------------------------------------------------------
    def check_names(self) -> list[str]:
        return [check_name(c) for c in self.checks]

    def rubric_ids(self) -> list[str]:
        return [str(r.get("id")) for r in self.rubric]

    def rubric_weights(self) -> dict[str, float]:
        return {str(r.get("id")): float(r.get("weight", 1)) for r in self.rubric}

    # ---- validation --------------------------------------------------------------
    def problems(self) -> list[str]:
        """Every problem with this spec (empty list = valid)."""
        p: list[str] = list(self._load_problems)
        if not NAME_RE.match(self.name or ""):
            p.append(f"name {self.name!r} must be 2-32 chars of lowercase letters, digits and dashes, "
                     "starting with a letter or digit")
        if not self.task:
            p.append("task is required: one sentence describing what the model should do")
        if '"""' in self.system_prompt:
            p.append('system_prompt must not contain """ (it is written into an Ollama Modelfile)')
        for token in ("<|im_start|>", "<|im_end|>"):
            if token in self.system_prompt:
                p.append(f"system_prompt must not contain the special token {token}")
        if self.output_format not in OUTPUT_FORMATS:
            p.append(f"output_format {self.output_format!r} must be one of {list(OUTPUT_FORMATS)}")
        if self.json_schema is not None:
            p += [f"json_schema: {e}" for e in schema_problems(self.json_schema)]
            if self.output_format != "json":
                p.append("json_schema is set but output_format is not 'json'")

        p += self._check_problems()
        p += self._rubric_problems()
        p += self._criteria_problems()
        p += self._generation_problems()
        if not self.checks and not self.rubric:
            p.append("define at least one check or one rubric axis, otherwise nothing can be measured")
        return p

    def validate(self, source: str = "spec") -> Spec:
        problems = self.problems()
        if problems:
            raise SpecError(problems, source)
        return self

    def _check_problems(self) -> list[str]:
        from .graders import validate_check  # lazy: graders imports this module

        p: list[str] = []
        seen: set[str] = set()
        for i, c in enumerate(self.checks):
            where = f"checks[{i}]"
            ctype = c.get("type")
            if ctype not in CHECK_TYPES:
                p.append(f"{where}.type {ctype!r} must be one of {list(CHECK_TYPES)}")
                continue
            before = len(p)
            unknown = sorted(set(c) - {"type", "name", *CHECK_KEYS[ctype]})
            if unknown:
                p.append(f"{where}: unknown key(s) {unknown} for {ctype}; allowed: "
                         f"{['type', 'name', *CHECK_KEYS[ctype]]}")
            name = check_name(c)
            if name == AUTO_CHECK:
                p.append(f"{where}: the check name {AUTO_CHECK!r} is reserved (ftm adds it automatically "
                         "for output_format: json); choose another `name`")
            if name in seen:
                p.append(f"{where}: duplicate check name {name!r}; give each check a unique `name`")
            seen.add(name)
            if ctype in JSON_ONLY_CHECKS and self.output_format != "json":
                p.append(f"{where}: {ctype} needs output_format: json")
            if ctype == "json_schema":
                if "schema" in c:
                    p += [f"{where}.schema: {e}" for e in schema_problems(c["schema"])]
                elif self.json_schema is None:
                    p.append(f"{where}: json_schema check needs a top-level json_schema (or its own `schema:`)")
            if ctype == "max_chars":
                v = c.get("value")
                if not isinstance(v, int) or isinstance(v, bool) or v <= 0:
                    p.append(f"{where}: max_chars needs a positive integer `value`")
            if ctype in ("regex", "not_regex"):
                pat = c.get("pattern")
                if not isinstance(pat, str) or not pat:
                    p.append(f"{where}: {ctype} needs a non-empty `pattern`")
                else:
                    try:
                        re.compile(pat)
                    except re.error as e:
                        p.append(f"{where}: pattern {pat!r} is not a valid regex ({e})")
            if ctype == "field_match":
                if not isinstance(c.get("path"), str) or not c.get("path"):
                    p.append(f"{where}: field_match needs a `path` such as 'items[].owner'")
                ratio = c.get("min_ratio", defaults.FIELD_MATCH_MIN_RATIO)
                if not _is_num(ratio) or not 0 <= ratio <= 1:
                    p.append(f"{where}: field_match min_ratio must be a number between 0 and 1")
            if len(p) == before:
                # Same validation the graders apply at eval time (path syntax, regex flags, ...), so a
                # spec accepted by `ftm init` never fails with BAD_CHECK after a long export.
                try:
                    validate_check(self, c, i)
                except FtmError as e:
                    p.append(e.message if e.message.startswith(where) else f"{where}: {e.message}")
        return p

    def _rubric_problems(self) -> list[str]:
        p: list[str] = []
        seen: set[str] = set()
        for i, r in enumerate(self.rubric):
            where = f"rubric[{i}]"
            rid = r.get("id")
            if not isinstance(rid, str) or not RUBRIC_ID_RE.match(rid):
                p.append(f"{where}.id {rid!r} must be a short lowercase id like 'accuracy'")
            elif rid in seen:
                p.append(f"{where}: duplicate rubric id {rid!r}")
            else:
                seen.add(rid)
            if not isinstance(r.get("description"), str) or not r.get("description", "").strip():
                p.append(f"{where}.description is required")
            anchors = r.get("anchors")
            if anchors is not None:
                if not isinstance(anchors, dict) or not anchors:
                    p.append(f"{where}.anchors must be a mapping like {{'1': ..., '3': ..., '5': ...}}")
                else:
                    bad = [k for k in anchors if str(k) not in ("1", "2", "3", "4", "5")]
                    if bad:
                        p.append(f"{where}.anchors keys must be 1-5, got {bad}")
            w = r.get("weight", 1)
            if not _is_num(w) or w <= 0:
                p.append(f"{where}.weight must be a positive number")
        return p

    def _criteria_problems(self) -> list[str]:
        p: list[str] = []
        n = len(self.acceptance_criteria)
        if not MIN_CRITERIA <= n <= MAX_CRITERIA:
            p.append(f"acceptance_criteria needs {MIN_CRITERIA}-{MAX_CRITERIA} measurable items, got {n}")
        rubric_ids = set(self.rubric_ids())
        check_names = set(self.check_names())
        if self.output_format == "json":
            check_names.add(AUTO_CHECK)  # graded automatically, so criteria may reference it
        seen: set[str] = set()
        for i, ac in enumerate(self.acceptance_criteria):
            where = f"acceptance_criteria[{i}]"
            aid = ac.get("id")
            if not isinstance(aid, str) or not aid.strip():
                p.append(f"{where}.id is required (e.g. AC-001)")
            elif aid in seen:
                p.append(f"{where}: duplicate id {aid!r}")
            else:
                seen.add(aid)
            if not isinstance(ac.get("description"), str) or not ac.get("description", "").strip():
                p.append(f"{where}.description is required")
            if ac.get("verify") not in VERIFY_KINDS:
                p.append(f"{where}.verify must be one of {list(VERIFY_KINDS)}")
            metric = ac.get("metric")
            if not isinstance(metric, str):
                p.append(f"{where}.metric is required (one of {list(BASE_METRICS)}, rubric:<id>, check:<name>)")
            elif metric.startswith("rubric:"):
                if metric[7:] not in rubric_ids:
                    p.append(f"{where}.metric {metric!r} refers to an unknown rubric id")
            elif metric.startswith("check:"):
                if metric[6:] not in check_names:
                    p.append(f"{where}.metric {metric!r} refers to an unknown check name")
            elif metric not in BASE_METRICS:
                p.append(f"{where}.metric {metric!r} must be one of {list(BASE_METRICS)}, rubric:<id> "
                         "or check:<name>")
            th = ac.get("threshold")
            if not _is_num(th) or not 0 <= th <= 1:
                p.append(f"{where}.threshold must be a number between 0 and 1 (metrics are normalised 0-1)")
        return p

    def _generation_problems(self) -> list[str]:
        p: list[str] = []
        g = self.generation
        unknown = sorted(set(g) - set(GENERATION_KEYS))
        if unknown:
            p.append(f"generation has unknown key(s) {unknown}; allowed: {list(GENERATION_KEYS)}")
        t = g.get("temperature")
        if not _is_num(t) or not 0 <= t <= 2:
            p.append("generation.temperature must be a number between 0 and 2")
        mt = g.get("max_tokens")
        if not _is_int(mt) or not 1 <= mt <= defaults.MCP_MAX_TOKENS:
            p.append(f"generation.max_tokens must be an integer between 1 and {defaults.MCP_MAX_TOKENS}")
        ctx = g.get("num_ctx")
        if not _is_int(ctx) or not 512 <= ctx <= 32768:
            p.append("generation.num_ctx must be an integer between 512 and 32768")
        elif _is_int(mt) and mt >= ctx:
            p.append("generation.max_tokens must be smaller than generation.num_ctx")
        if "top_p" in g and (not _is_num(g["top_p"]) or not 0 < g["top_p"] <= 1):
            p.append("generation.top_p must be a number in (0, 1]")
        if "top_k" in g and (not _is_int(g["top_k"]) or g["top_k"] < 1):
            p.append("generation.top_k must be a positive integer")
        unknown_t = sorted(set(self.targets) - set(TARGET_KEYS))
        if unknown_t:
            p.append(f"targets has unknown key(s) {unknown_t}; allowed: {list(TARGET_KEYS)}")
        mtps = self.targets.get("min_tokens_per_sec")
        if not _is_num(mtps) or mtps < 0:
            p.append("targets.min_tokens_per_sec must be a non-negative number")
        return p


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


# ---- loading ---------------------------------------------------------------------
def parse_spec_text(text: str, source: str = "spec") -> Spec:
    import yaml  # light env dependency; imported lazily so `ftm.spec` stays cheap to import

    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as e:
        mark = getattr(e, "problem_mark", None)
        where = f" at line {mark.line + 1}, column {mark.column + 1}" if mark else ""
        raise SpecError([f"invalid YAML{where}: {getattr(e, 'problem', None) or e}"], source) from e
    return Spec.from_dict(raw).validate(source)


def load_spec(path: Path | str) -> Spec:
    path = Path(path)
    if not path.is_file():
        raise FtmError("NO_SPEC", f"Spec file not found: {path}",
                       hint="Write a spec.yaml first (start from ftm.spec.SPEC_TEMPLATE) and pass its path.")
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as e:
        raise FtmError("BAD_SPEC", f"Cannot read spec {path}: {e}",
                       hint="Save spec.yaml as UTF-8 text and check file permissions.") from e
    return parse_spec_text(text, source=str(path))


def spec_sha256(path: Path | str) -> str:
    return sha256_file(Path(path))


# ---- JSON Schema subset --------------------------------------------------------------
def schema_problems(schema: Any, path: str = "$") -> list[str]:
    """Problems with a schema itself: unsupported keywords would silently not be enforced."""
    if not isinstance(schema, dict):
        return [f"{path}: schema must be a mapping"]
    p: list[str] = []
    unsupported = sorted(k for k in schema if k not in SCHEMA_ENFORCED and k not in SCHEMA_ANNOTATIONS)
    if unsupported:
        p.append(f"{path}: unsupported keyword(s) {unsupported}; supported: {list(SCHEMA_ENFORCED)}")
    t = schema.get("type")
    if t is not None:
        types = t if isinstance(t, list) else [t]
        bad = [x for x in types if x not in SCHEMA_TYPES]
        if bad or not types:
            p.append(f"{path}.type {t!r} must be one of {list(SCHEMA_TYPES)} (or a list of them)")
    props = schema.get("properties")
    if props is not None:
        if not isinstance(props, dict):
            p.append(f"{path}.properties must be a mapping")
        else:
            for k, sub in props.items():
                p += schema_problems(sub, f"{path}.properties.{k}")
    req = schema.get("required")
    if req is not None and (not isinstance(req, list) or not all(isinstance(x, str) for x in req)):
        p.append(f"{path}.required must be a list of property names")
    if "items" in schema:
        p += schema_problems(schema["items"], f"{path}.items")
    if "enum" in schema and (not isinstance(schema["enum"], list) or not schema["enum"]):
        p.append(f"{path}.enum must be a non-empty list")
    for key in ("minItems", "maxItems"):
        if key in schema and (not _is_int(schema[key]) or schema[key] < 0):
            p.append(f"{path}.{key} must be a non-negative integer")
    ap = schema.get("additionalProperties")
    if ap is not None and not isinstance(ap, bool):
        p.append(f"{path}.additionalProperties must be true or false (schemas are not supported)")
    return p


def _type_ok(value: Any, t: str) -> bool:
    if t == "object":
        return isinstance(value, dict)
    if t == "array":
        return isinstance(value, list)
    if t == "string":
        return isinstance(value, str)
    if t == "boolean":
        return isinstance(value, bool)
    if t == "null":
        return value is None
    if t == "integer":
        return (_is_int(value)) or (isinstance(value, float) and value.is_integer())
    if t == "number":
        return _is_num(value)
    return False


def validate_json_schema(obj: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Validate `obj` against the supported subset; returns human-readable errors (empty = valid).

    Supported: type (incl. lists of types), properties, required, items (single schema), enum,
    minItems, maxItems, additionalProperties (boolean). Annotation keywords are ignored.
    """
    errors: list[str] = []
    t = schema.get("type")
    if t is not None:
        types = t if isinstance(t, list) else [t]
        if not any(_type_ok(obj, x) for x in types):
            errors.append(f"{path}: expected {' or '.join(types)}, got {_json_type(obj)}")
            return errors  # deeper checks on the wrong type only add noise
    if "enum" in schema and obj not in schema["enum"]:
        errors.append(f"{path}: {obj!r} is not one of {schema['enum']}")
    if isinstance(obj, dict):
        props = schema.get("properties") or {}
        for key in schema.get("required") or []:
            if key not in obj:
                errors.append(f"{path}: missing required property {key!r}")
        for key, sub in props.items():
            if key in obj and isinstance(sub, dict):
                errors += validate_json_schema(obj[key], sub, f"{path}.{key}")
        if schema.get("additionalProperties") is False:
            extra = sorted(k for k in obj if k not in props)
            if extra:
                errors.append(f"{path}: unexpected property(ies) {extra}")
    if isinstance(obj, list):
        if "minItems" in schema and len(obj) < schema["minItems"]:
            errors.append(f"{path}: expected at least {schema['minItems']} item(s), got {len(obj)}")
        if "maxItems" in schema and len(obj) > schema["maxItems"]:
            errors.append(f"{path}: expected at most {schema['maxItems']} item(s), got {len(obj)}")
        items = schema.get("items")
        if isinstance(items, dict):
            for i, v in enumerate(obj):
                errors += validate_json_schema(v, items, f"{path}[{i}]")
    return errors


def _json_type(v: Any) -> str:
    for t in ("null", "boolean", "integer", "number", "string", "array", "object"):
        if _type_ok(v, t):
            return t
    return type(v).__name__


# ---- template ------------------------------------------------------------------------
SPEC_TEMPLATE = '''\
# ftm task spec (ARCHITECTURE.md section 4). Every field below is checked by `ftm init`.
# Demo task: messy meeting notes -> JSON action items.

# Project name: 2-32 chars, lowercase letters/digits/dashes. The Ollama model becomes ftm-<name>.
name: notes2json

# One sentence: what the fine-tuned model must do.
task: "Turn messy meeting notes into a JSON list of action items."

# Sent as the system message in training and serving (written into the Ollama Modelfile).
system_prompt: >-
  You extract action items from meeting notes. Reply with JSON only, no prose:
  {"items": [{"task": str, "owner": str or null, "due": str or null, "priority": "low"|"medium"|"high"}]}.
  Use null when the notes do not say. Never invent owners or dates.

input_description: "Free-form meeting notes, 3-40 lines, typos and shorthand allowed."
output_description: 'JSON object {"items": [{"task", "owner", "due", "priority"}]}'

# json | text. json enables the json_valid / json_schema / field_match checks.
output_format: json

# Optional JSON Schema subset: type, properties, required, items, enum, minItems, maxItems,
# additionalProperties (true/false). Other keywords are rejected because they would not be enforced.
json_schema:
  type: object
  required: [items]
  additionalProperties: false
  properties:
    items:
      type: array
      items:
        type: object
        required: [task, owner, due, priority]
        properties:
          task: {type: string}
          owner: {type: [string, "null"]}
          due: {type: [string, "null"]}
          priority: {type: string, enum: [low, medium, high]}

# Free-text style notes from the user; shown to the judge.
preferences: "Short imperative task phrasing. Keep the owner's name exactly as written in the notes."

# 3-7 measurable criteria. verify: check | judge | human.
# metric: check_pass_rate | quality | score | rubric:<rubric id> | check:<check name>.
# threshold: 0-1 (every metric is normalised to 0-1).
acceptance_criteria:
  - id: AC-001
    description: "Output is valid JSON matching the schema"
    verify: check
    metric: check:json_schema
    threshold: 0.95
  - id: AC-002
    description: "Owners match the reference for at least 80% of items"
    verify: check
    metric: check:owners
    threshold: 0.8
  - id: AC-003
    description: "Judged accuracy: items reflect what the notes actually say"
    verify: judge
    metric: rubric:accuracy
    threshold: 0.75
  - id: AC-004
    description: "Overall score (checks + judge/user quality) is high"
    verify: judge
    metric: score
    threshold: 0.8

# Deterministic graders run on every golden item. `name` defaults to `type` and must be unique.
checks:
  - {type: json_valid}
  - {type: json_schema}
  - {type: max_chars, value: 4000}
  - {type: not_regex, pattern: "<think>|```", name: no_wrappers}
  - {type: field_match, path: "items[].owner", min_ratio: 0.8, name: owners}
  # Nullable string fields: a schema accepts the string "null" where JSON null is meant; forbid it.
  - {type: not_regex, pattern: '"(owner|due)": *"(null|None|unknown|n/a)"', flags: i, name: no_null_strings}

# Judge axes, scored 1-5 against the anchors; weight sets their share of the quality score.
rubric:
  - id: accuracy
    description: "Items match what the notes actually say; nothing invented, nothing missed"
    anchors: {"1": "mostly wrong or invented", "3": "some items missing or wrong", "5": "complete and exact"}
    weight: 2
  - id: style
    description: "Tasks are short imperative phrases; priorities are sensible"
    anchors: {"1": "verbose or unusable", "3": "mixed", "5": "crisp and consistent"}
    weight: 1

# Serving parameters (also written into the Ollama Modelfile). top_p/top_k default to Qwen3's
# non-thinking recommendation.
generation: {temperature: 0.2, max_tokens: 768, num_ctx: 4096}

# Speed floor for accepting a round, measured through Ollama on this machine.
targets: {min_tokens_per_sec: 15}
'''
