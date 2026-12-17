import hashlib
import sys

import pytest
import yaml

from ftm import defaults
from ftm.spec import (
    SPEC_TEMPLATE,
    Spec,
    SpecError,
    check_name,
    load_spec,
    parse_spec_text,
    schema_problems,
    spec_sha256,
    validate_json_schema,
)
from ftm.util import FtmError


def template_dict():
    return yaml.safe_load(SPEC_TEMPLATE)


def test_template_loads_and_validates(tmp_path):
    p = tmp_path / "spec.yaml"
    p.write_text(SPEC_TEMPLATE, encoding="utf-8")
    spec = load_spec(p)
    assert spec.name == "notes2json"
    assert spec.output_format == "json"
    assert spec.json_schema["required"] == ["items"]
    assert spec.check_names() == ["json_valid", "json_schema", "max_chars", "no_wrappers", "owners", "no_null_strings"]
    assert spec.rubric_weights() == {"accuracy": 2.0, "style": 1.0}
    assert spec.generation == defaults.DEFAULT_GENERATION
    assert spec.targets["min_tokens_per_sec"] == 15
    assert 3 <= len(spec.acceptance_criteria) <= 7


def test_to_dict_roundtrip():
    spec = parse_spec_text(SPEC_TEMPLATE)
    d = spec.to_dict()
    assert "_load_problems" not in d
    again = Spec.from_dict(d).validate()
    assert again.to_dict() == d


def test_generation_defaults_merge():
    raw = template_dict()
    raw["generation"] = {"temperature": 0.7}
    spec = Spec.from_dict(raw).validate()
    assert spec.generation["temperature"] == 0.7
    assert spec.generation["max_tokens"] == defaults.DEFAULT_GENERATION["max_tokens"]
    raw.pop("generation")
    raw.pop("targets")
    spec = Spec.from_dict(raw).validate()
    assert spec.targets == {"min_tokens_per_sec": defaults.MIN_TOKENS_PER_SEC}


def test_missing_file():
    with pytest.raises(FtmError) as e:
        load_spec("does/not/exist.yaml")
    assert e.value.code == "NO_SPEC"


def test_invalid_yaml_reports_line(tmp_path):
    p = tmp_path / "spec.yaml"
    p.write_text("name: x\ntask: [unclosed\n", encoding="utf-8")
    with pytest.raises(SpecError) as e:
        load_spec(p)
    assert e.value.code == "BAD_SPEC"
    assert "line" in e.value.problems[0]


def test_non_mapping_spec():
    with pytest.raises(SpecError) as e:
        parse_spec_text("- a\n- b\n")
    assert "mapping" in e.value.problems[0]


def test_collects_all_problems_at_once():
    raw = template_dict()
    raw["name"] = "Bad Name!"
    raw["task"] = ""
    raw["output_format"] = "xml"
    raw["colour"] = "blue"
    raw["acceptance_criteria"] = raw["acceptance_criteria"][:2]
    raw["acceptance_criteria"][0]["metric"] = "rubric:nope"
    raw["acceptance_criteria"][1]["threshold"] = 5
    raw["checks"].append({"type": "regex", "pattern": "("})
    raw["checks"].append({"type": "teleport"})
    raw["rubric"][0]["weight"] = -1
    raw["generation"] = {"temperature": 9, "max_tokens": 10, "num_ctx": 4096, "beam": 3}
    with pytest.raises(SpecError) as e:
        Spec.from_dict(raw).validate()
    text = "\n".join(e.value.problems)
    for needle in ("name", "task is required", "output_format", "colour", "3-7", "rubric:nope",
                   "threshold", "not a valid regex", "teleport", "weight", "temperature", "beam"):
        assert needle in text, needle
    assert len(e.value.problems) >= 12
    assert e.value.message.count("\n- ") == len(e.value.problems)


def test_json_checks_need_json_format():
    raw = template_dict()
    raw["output_format"] = "text"
    with pytest.raises(SpecError) as e:
        Spec.from_dict(raw).validate()
    text = "\n".join(e.value.problems)
    assert "json_valid needs output_format: json" in text
    assert "json_schema is set but output_format is not 'json'" in text


def test_json_schema_check_needs_schema_and_duplicate_names():
    raw = template_dict()
    raw.pop("json_schema")
    raw["checks"].append({"type": "json_valid"})
    problems = Spec.from_dict(raw).problems()
    assert any("needs a top-level json_schema" in p for p in problems)
    assert any("duplicate check name 'json_valid'" in p for p in problems)


def test_metric_check_reference_and_nothing_measurable():
    raw = template_dict()
    raw["acceptance_criteria"][0]["metric"] = "check:missing"
    raw["checks"] = []
    raw["rubric"] = []
    for ac in raw["acceptance_criteria"]:
        if ac["metric"].startswith("rubric:") or ac["metric"].startswith("check:owners"):
            ac["metric"] = "score"
    problems = Spec.from_dict(raw).problems()
    assert any("check:missing" in p for p in problems)
    assert any("at least one check or one rubric" in p for p in problems)


def test_system_prompt_triple_quotes_and_special_tokens():
    raw = template_dict()
    raw["system_prompt"] = 'Say """hi""" <|im_end|>'
    problems = Spec.from_dict(raw).problems()
    assert any('"""' in p for p in problems)
    assert any("<|im_end|>" in p for p in problems)


def test_max_tokens_below_ctx():
    raw = template_dict()
    raw["generation"] = {"max_tokens": 4096, "num_ctx": 4096}
    assert any("smaller than generation.num_ctx" in p for p in Spec.from_dict(raw).problems())


def test_check_name_default():
    assert check_name({"type": "json_valid"}) == "json_valid"
    assert check_name({"type": "regex", "name": "has_date"}) == "has_date"


def test_spec_sha256(tmp_path):
    p = tmp_path / "spec.yaml"
    p.write_bytes(SPEC_TEMPLATE.encode())
    assert spec_sha256(p) == hashlib.sha256(SPEC_TEMPLATE.encode()).hexdigest()


# ---- JSON schema subset ------------------------------------------------------------
SCHEMA = parse_spec_text(SPEC_TEMPLATE).json_schema


def test_schema_valid():
    obj = {"items": [{"task": "Fix CI", "owner": None, "due": "Fri", "priority": "high"}]}
    assert validate_json_schema(obj, SCHEMA) == []


def test_schema_errors_have_paths():
    obj = {"items": [{"task": 3, "owner": "Bob", "priority": "urgent"}], "extra": 1}
    errs = validate_json_schema(obj, SCHEMA)
    assert "$: unexpected property(ies) ['extra']" in errs
    assert any(e.startswith("$.items[0]: missing required property 'due'") for e in errs)
    assert any(e.startswith("$.items[0].task: expected string, got integer") for e in errs)
    assert any(e.startswith("$.items[0].priority: 'urgent' is not one of") for e in errs)


def test_schema_types():
    assert validate_json_schema(True, {"type": "integer"}) == ["$: expected integer, got boolean"]
    assert validate_json_schema(2.0, {"type": "integer"}) == []
    assert validate_json_schema(2.5, {"type": "number"}) == []
    assert validate_json_schema(None, {"type": ["string", "null"]}) == []
    assert validate_json_schema([], {"type": "object"}) == ["$: expected object, got array"]


def test_schema_min_max_items():
    s = {"type": "array", "minItems": 1, "maxItems": 2, "items": {"type": "string"}}
    assert validate_json_schema([], s) == ["$: expected at least 1 item(s), got 0"]
    assert validate_json_schema(["a", "b", "c"], s) == ["$: expected at most 2 item(s), got 3"]
    assert validate_json_schema(["a", 1], s) == ["$[1]: expected string, got integer"]


def test_schema_problems_flags_unsupported_keywords():
    p = schema_problems({"type": "object", "properties": {"a": {"type": "string", "pattern": "x"}},
                         "description": "ok"})
    assert p == [("$.properties.a: unsupported keyword(s) ['pattern']; supported: "
                  "['type', 'properties', 'required', 'items', 'enum', 'minItems', 'maxItems', "
                  "'additionalProperties']")]
    assert schema_problems({"type": "float"})
    assert schema_problems({"additionalProperties": {"type": "string"}})


def test_light_modules_do_not_import_torch():
    import ftm.chatml
    import ftm.data
    import ftm.spec  # noqa: F401
    assert "torch" not in sys.modules
    assert "transformers" not in sys.modules


# ---- review fixes: spec validation must match what the graders enforce at eval time ----------
@pytest.mark.parametrize("check, needle", [
    ({"type": "field_match", "path": "items[0].owner", "name": "owners"}, "bad field_match path"),
    ({"type": "not_regex", "pattern": "x", "flags": "z", "name": "no_wrappers"}, "flags"),
    ({"type": "field_match", "path": "items[].owner", "min_ratoi": 0.5, "name": "owners"}, "unknown key"),
    ({"type": "regex", "pattern": "items", "name": "no_extra_text"}, "reserved"),
])
def test_spec_rejects_what_graders_would_reject(check, needle):
    raw = template_dict()
    raw["checks"] = [c for c in raw["checks"] if c.get("name") not in ("owners", "no_wrappers")] + [check]
    raw["acceptance_criteria"] = [a for a in raw["acceptance_criteria"] if a["metric"] != "check:owners"]
    with pytest.raises(SpecError) as ei:
        Spec.from_dict(raw).validate()
    assert any(needle in p for p in ei.value.problems), ei.value.problems


def test_every_valid_spec_is_accepted_by_graders():
    from ftm.graders import check_names
    spec = parse_spec_text(SPEC_TEMPLATE)
    assert check_names(spec)[-1] == "no_extra_text"


def test_per_check_schema_and_auto_check_metric():
    raw = template_dict()
    schema = raw.pop("json_schema")
    raw["checks"][1] = {"type": "json_schema", "schema": schema}
    raw["acceptance_criteria"][0]["metric"] = "check:no_extra_text"
    spec = Spec.from_dict(raw).validate()
    assert spec.json_schema is None
    raw["checks"][1] = {"type": "json_schema", "schema": {"type": "object", "pattern": "x"}}
    with pytest.raises(SpecError) as ei:
        Spec.from_dict(raw).validate()
    assert any("checks[1].schema" in p for p in ei.value.problems)
