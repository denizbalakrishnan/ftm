import json
from dataclasses import dataclass, field
from typing import Any

import pytest

from ftm import graders
from ftm.graders import check_names, extract_json, extract_path, overlap_ratio, resolve_check_name, run_checks
from ftm.util import FtmError

SCHEMA = {
    "type": "object",
    "required": ["items"],
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["task", "owner"],
                "properties": {
                    "task": {"type": "string"},
                    "owner": {"type": "string"},
                    "priority": {"enum": ["low", "medium", "high"]},
                },
            },
        }
    },
}
REF = json.dumps({"items": [{"task": "Send deck", "owner": "Ana", "priority": "high"},
                            {"task": "Book room", "owner": "Bo", "priority": "low"}]})


def spec(checks, output_format="text", json_schema=None):
    return {"checks": checks, "output_format": output_format, "json_schema": json_schema}


# ---- JSON extraction -------------------------------------------------------------
def test_extract_json_plain_with_whitespace_is_clean():
    parsed, clean = extract_json('  \n {"a": 1}\n\n')
    assert parsed == {"a": 1} and clean


def test_extract_json_single_fence_not_clean():
    parsed, clean = extract_json('```json\n{"a": 1}\n```')
    assert parsed == {"a": 1} and not clean
    parsed, clean = extract_json('Here you go:\n```\n[1, 2]\n```\nThanks')
    assert parsed == [1, 2] and not clean


def test_extract_json_two_fences_or_prose_fail():
    parsed, _ = extract_json('```json\n{"a": 1}\n```\n```json\n{"b": 2}\n```')
    assert parsed is graders._NO_JSON
    parsed, _ = extract_json('The answer is {"a": 1}')
    assert parsed is graders._NO_JSON
    assert extract_json("")[0] is graders._NO_JSON
    assert extract_json(None)[0] is graders._NO_JSON


# ---- json_valid / no_extra_text ------------------------------------------------------
def test_json_valid_and_auto_no_extra_text():
    s = spec([{"type": "json_valid"}], output_format="json")
    assert check_names(s) == ["json_valid", "no_extra_text"]
    r = run_checks(s, '{"items": []}', None)
    assert r == {"checks": {"json_valid": True, "no_extra_text": True}, "check_pass": True,
                 "check_score": 1.0, "details": {}}
    r = run_checks(s, 'Sure!\n```json\n{"items": []}\n```', None)
    assert r["checks"] == {"json_valid": True, "no_extra_text": False}
    assert r["check_score"] == 0.5 and not r["check_pass"]
    assert "no_extra_text" in r["details"]
    r = run_checks(s, "not json", None)
    assert r["checks"] == {"json_valid": False, "no_extra_text": False}
    assert r["details"]["json_valid"] == "output contains no parseable JSON"


def test_no_extra_text_not_added_for_text_format_or_when_declared():
    assert check_names(spec([{"type": "json_valid"}])) == ["json_valid"]
    s = spec([{"type": "no_extra_text"}], output_format="json")
    assert check_names(s) == ["no_extra_text"]


# ---- json_schema ----------------------------------------------------------------------
def test_json_schema_pass_and_fail():
    s = spec([{"type": "json_schema"}], json_schema=SCHEMA)
    assert run_checks(s, REF, None)["check_pass"]
    bad = json.dumps({"items": [{"task": "x", "priority": "urgent"}]})
    r = run_checks(s, bad, None)
    assert not r["check_pass"]
    assert "owner" in r["details"]["json_schema"] and "urgent" in r["details"]["json_schema"]
    assert not run_checks(s, "nope", None)["check_pass"]
    assert not run_checks(s, "[]", None)["check_pass"]


def test_json_schema_check_level_schema_overrides():
    s = spec([{"type": "json_schema", "schema": {"type": "array", "items": {"type": "integer"}}}])
    assert run_checks(s, "[1, 2.0, 3]", None)["check_pass"]
    assert not run_checks(s, "[1, true]", None)["check_pass"]


def test_json_schema_type_subtleties():
    s = spec([{"type": "json_schema"}], json_schema={"type": "object", "properties": {
        "n": {"type": "integer"}, "x": {"type": "number"}, "s": {"type": ["string", "null"]}}})
    assert run_checks(s, '{"n": 2.0, "x": 1, "s": null}', None)["check_pass"]
    r = run_checks(s, '{"n": true, "x": false, "s": 3}', None)
    assert not r["check_pass"] and r["details"]["json_schema"].count("expected") == 3


def test_json_schema_without_schema_is_config_error():
    with pytest.raises(FtmError) as e:
        run_checks(spec([{"type": "json_schema"}]), "{}", None)
    assert e.value.code == "BAD_CHECK" and "json_schema" in e.value.message


# ---- max_chars, regex, not_regex ----------------------------------------------------
def test_max_chars_counts_stripped_output():
    s = spec([{"type": "max_chars", "value": 5}])
    assert run_checks(s, "  abcde \n", None)["check_pass"]
    r = run_checks(s, "abcdef", None)
    assert not r["check_pass"] and r["details"]["max_chars"] == "6 chars > 5"


def test_regex_and_not_regex_with_names():
    s = spec([{"type": "regex", "pattern": r"\bowner\b", "name": "mentions_owner"},
              {"type": "not_regex", "pattern": r"(?i)as an ai", "name": "no_disclaimer"},
              {"type": "regex", "pattern": "^DONE$", "flags": "im"}])
    assert check_names(s) == ["mentions_owner", "no_disclaimer", "regex"]
    r = run_checks(s, "the owner is Ana\ndone", None)
    assert r["check_pass"]
    r = run_checks(s, "As an AI, I think", None)
    assert r["checks"] == {"mentions_owner": False, "no_disclaimer": False, "regex": False}
    assert r["check_score"] == 0.0


def test_duplicate_names_get_suffixes():
    s = spec([{"type": "regex", "pattern": "a"}, {"type": "regex", "pattern": "b"},
              {"type": "regex", "pattern": "c"}])
    assert check_names(s) == ["regex", "regex#2", "regex#3"]
    r = run_checks(s, "ab", None)
    assert r["checks"] == {"regex": True, "regex#2": True, "regex#3": False}
    assert r["check_score"] == pytest.approx(0.6667)


def test_resolve_check_name():
    s = spec([{"type": "regex", "pattern": "a", "name": "has_a"}, {"type": "exact_match"},
              {"type": "not_regex", "pattern": "x"}, {"type": "not_regex", "pattern": "y", "name": "no_y"}],
             output_format="json")
    assert resolve_check_name(s, "has_a") == "has_a"
    assert resolve_check_name(s, "exact_match") == "exact_match"
    assert resolve_check_name(s, "regex") == "has_a"  # the only regex check, by type
    assert resolve_check_name(s, "not_regex") == "not_regex"  # exact name wins over type
    assert resolve_check_name(s, "no_extra_text") == "no_extra_text"
    assert resolve_check_name(s, "missing") is None


# ---- field_match ------------------------------------------------------------------------
def test_extract_path():
    obj = json.loads(REF)
    assert extract_path(obj, "items[].owner") == ["Ana", "Bo"]
    assert extract_path(obj, "items[]") == obj["items"]
    assert extract_path(obj, "items") == [obj["items"]]
    assert extract_path([{"a": 1}, {"b": 2}, 3], "[].a") == [1]
    assert extract_path({"x": {"y": [[1], [2]]}}, "x.y[]") == [[1], [2]]
    assert extract_path("str", "items[].owner") == []


def test_overlap_ratio_multiset_and_normalisation():
    assert overlap_ratio(["Ana", "bo "], ["ana", "Bo"]) == 1.0
    assert overlap_ratio(["Ana", "Ana"], ["Ana", "Bo"]) == 0.5
    assert overlap_ratio(["Ana"], ["Ana", "Bo"]) == 0.5  # missing values hurt
    assert overlap_ratio(["Ana", "Bo", "Cy", "Di"], ["Ana", "Bo"]) == 0.5  # extras hurt too
    assert overlap_ratio([], []) == 1.0
    assert overlap_ratio([1.0, True, None], [1, True, None]) == 1.0
    assert overlap_ratio([1], [True]) == 0.0
    assert overlap_ratio([{"b": 1, "a": 2}], [{"a": 2, "b": 1}]) == 1.0


def test_field_match_pass_fail_and_default_ratio():
    s = spec([{"type": "field_match", "path": "items[].owner"},
              {"type": "field_match", "path": "items[].priority", "min_ratio": 0.5, "name": "priority"}])
    assert check_names(s) == ["field_match", "priority"]
    out = json.dumps({"items": [{"owner": "ana", "priority": "high"}, {"owner": "Cy", "priority": "high"}]})
    r = run_checks(s, out, REF)
    assert r["checks"] == {"field_match": False, "priority": True}
    assert "overlap 0.50 < 0.8" in r["details"]["field_match"]
    fenced = "```json\n" + json.dumps({"items": [{"owner": "Bo"}, {"owner": "ANA"}]}) + "\n```"
    assert run_checks(s, fenced, REF)["checks"]["field_match"] is True


def test_field_match_unparseable_output_or_reference():
    s = spec([{"type": "field_match", "path": "items[].owner"}])
    r = run_checks(s, "nope", REF)
    assert r["details"]["field_match"] == "output contains no parseable JSON"
    r = run_checks(s, REF, "plain text reference")
    assert r["details"]["field_match"] == "reference has no parseable JSON"
    r = run_checks(s, REF, None)
    assert not r["check_pass"]


# ---- exact_match ------------------------------------------------------------------------
def test_exact_match():
    s = spec([{"type": "exact_match"}])
    assert run_checks(s, "  Paris\n", "Paris")["check_pass"]
    assert not run_checks(s, "paris", "Paris")["check_pass"]
    assert run_checks(s, "x", None)["details"]["exact_match"] == "no reference to compare with"


# ---- aggregate behaviour / config errors -------------------------------------------------
def test_no_checks_passes_trivially_and_none_output():
    assert run_checks(spec([]), "anything", None) == {"checks": {}, "check_pass": True,
                                                       "check_score": 1.0, "details": {}}
    r = run_checks(spec([{"type": "max_chars", "value": 3}]), None, None)
    assert r["check_pass"]


@pytest.mark.parametrize("check, fragment", [
    ({"type": "nope"}, "unknown check type"),
    ({"type": "max_chars"}, "positive integer"),
    ({"type": "max_chars", "value": True}, "positive integer"),
    ({"type": "regex"}, "non-empty `pattern`"),
    ({"type": "regex", "pattern": "("}, "invalid regex"),
    ({"type": "regex", "pattern": "a", "flags": "q"}, "flags"),
    ({"type": "field_match"}, "path"),
    ({"type": "field_match", "path": "items[.owner"}, "bad field_match path"),
    ({"type": "field_match", "path": "a..b"}, "bad field_match path"),
    ({"type": "field_match", "path": "a", "min_ratio": 2}, "min_ratio"),
])
def test_bad_check_config_raises(check, fragment):
    with pytest.raises(FtmError) as e:
        run_checks(spec([check]), "x", "x")
    assert e.value.code == "BAD_CHECK" and fragment in e.value.message
    assert e.value.hint


@dataclass
class _Check:
    type: str
    value: Any = None
    pattern: Any = None
    name: Any = None
    path: Any = None
    min_ratio: Any = None


@dataclass
class _Spec:
    output_format: str = "json"
    json_schema: Any = None
    checks: list = field(default_factory=list)


def test_accepts_dataclass_spec_and_checks_with_none_fields():
    s = _Spec(checks=[_Check(type="json_valid"), _Check(type="max_chars", value=1000),
                      _Check(type="field_match", path="items[].owner")])
    # None fields on the dataclass (e.g. min_ratio) mean "use the default"
    assert check_names(s) == ["json_valid", "max_chars", "field_match", "no_extra_text"]
    r = run_checks(s, REF, REF)
    assert r["check_pass"] and r["check_score"] == 1.0
