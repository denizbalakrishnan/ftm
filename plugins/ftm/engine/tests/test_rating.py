from __future__ import annotations

import json

import pytest
from g_round_fixtures import (
    golden_input,
    judgment,
    make_project,
    out_row,
    spec,
    write_judgments,
    write_outputs,
)

from ftm import defaults
from ftm.rating import choose_items, record_ratings, sample_for_rating
from ftm.util import FtmError, read_json, read_jsonl


def _rows(n):
    return [{"id": f"g{i:03d}", "judge_quality": None, "check_score": None} for i in range(n)]


def test_choose_items_lowest_disagreement_then_random():
    rows = [{"id": "a", "judge_quality": 0.9, "check_score": 1.0},
            {"id": "b", "judge_quality": 0.1, "check_score": 0.5},
            {"id": "c", "judge_quality": 0.2, "check_score": 1.0},
            {"id": "d", "judge_quality": 0.95, "check_score": 0.0},   # biggest disagreement
            {"id": "e", "judge_quality": 0.5, "check_score": 0.5},
            {"id": "f", "judge_quality": 0.6, "check_score": 0.5},
            {"id": "g", "judge_quality": 0.7, "check_score": 0.5}]
    picks = choose_items(rows, 5, round=1)
    assert picks[:3] == [("b", "lowest judge quality"), ("c", "lowest judge quality"),
                         ("d", "checks and judge disagree most")]
    assert [r for _, r in picks[3:]] == ["random", "random"]
    assert len({i for i, _ in picks}) == 5
    assert picks == choose_items(rows, 5, round=1)  # seeded
    many = _rows(30)
    assert choose_items(many, 10, round=2) != choose_items(many, 10, round=3)  # seed includes the round


def test_choose_items_small_k_and_no_signals():
    assert len(choose_items(_rows(3), 10, round=0)) == 3
    picks = choose_items(_rows(10), 4, round=0)
    assert len(picks) == 4 and all(r == "random" for _, r in picks)
    rows = [{"id": "a", "judge_quality": 0.1, "check_score": 1.0}, {"id": "b", "judge_quality": 0.2, "check_score": 1.0}]
    assert [r for _, r in choose_items(rows, 1, round=0)] == ["lowest judge quality"]


def test_sample_for_rating_truncates_and_saves_sample(tmp_path):
    _, pp, _ = make_project(tmp_path, state="judged")
    long_out = "ok " + "x" * (defaults.RATING_DISPLAY_CHARS + 100)
    rows = [out_row(i) for i in range(8)]
    rows[3] = out_row(3, output=long_out, passed=(False, True))
    write_outputs(pp, 0, rows)
    write_judgments(pp, 0, [judgment(i, 5, 5, evidence="good") for i in range(8) if i not in (2, 5)]
                    + [judgment(2, 1, 1, evidence="wrong"), judgment(5, 2, 2, evidence="meh")])
    rep = sample_for_rating(pp, spec(), 0, k=5)
    items = rep["items"]
    assert len(items) == 5
    assert [i["id"] for i in items[:2]] == ["g002", "g005"]
    assert items[2]["id"] == "g003" and items[2]["failed_checks"] == ["max_chars"]
    assert len(items[2]["output"]) == defaults.RATING_DISPLAY_CHARS and items[2]["output"].endswith("…")
    assert items[0]["input"] == golden_input(2) and items[0]["reference"] == "ok note 2"
    assert "1-5" in rep["scale"] and "correction" in rep["record_format"]
    assert read_json(pp.round_dir(0) / "rating_sample.json")["ids"] == [i["id"] for i in items]


def test_sample_errors(tmp_path):
    _, pp, _ = make_project(tmp_path)
    with pytest.raises(FtmError) as e:
        sample_for_rating(pp, spec(), 0)
    assert e.value.code == "NO_EVAL"
    write_outputs(pp, 0, [out_row(0)])
    with pytest.raises(FtmError):
        sample_for_rating(pp, spec(), 0, k=0)


def _ratings_file(tmp_path, rows, name="ratings.json"):
    f = tmp_path / name
    f.write_text(json.dumps(rows), encoding="utf-8")
    return f


def test_record_ratings_merges_and_writes_feedback_rows(tmp_path):
    _, pp, _ = make_project(tmp_path, state="judged", n_golden=4)
    write_outputs(pp, 0, [out_row(i) for i in range(4)])
    f1 = _ratings_file(tmp_path, [{"id": "g000", "rating": 2, "comment": "too long", "correction": "ok short"},
                                  {"id": "g001", "rating": "good"}])
    rep = record_ratings(pp, 0, f1)
    assert rep["recorded"] == 2 and rep["corrections"] == 1 and rep["skipped"] is False and rep["veto"] is False
    ratings = read_jsonl(pp.round_dir(0) / "ratings.jsonl")
    assert ratings[1] == {"id": "g001", "rating": 5, "comment": "", "correction": ""}
    fb = read_jsonl(pp.source_dir("feedback") / "r000-ratings.jsonl")
    assert len(fb) == 1
    row = fb[0]
    assert row["source"] == "feedback" and row["id"] == "fb-r000-g000"
    assert row["messages"][-1] == {"role": "assistant", "content": "ok short"}
    assert row["messages"][-2] == {"role": "user", "content": golden_input(0)}
    assert row["messages"][0]["role"] == "system"  # from the golden record
    assert row["meta"]["golden_id"] == "g000" and row["meta"]["round"] == 0
    # second batch: merge by id, regenerate corrections without duplicates
    f2 = _ratings_file(tmp_path, [{"id": "g000", "rating": 1, "correction": "ok shorter"},
                                  {"id": "g002", "rating": 4, "correction": "ok two"}], "r2.json")
    rep = record_ratings(pp, 0, f2)
    assert rep["total_rated"] == 3 and rep["corrections"] == 2
    fb = read_jsonl(pp.source_dir("feedback") / "r000-ratings.jsonl")
    assert sorted(r["messages"][-1]["content"] for r in fb) == ["ok shorter", "ok two"]


def test_record_ratings_falls_back_to_eval_input_without_golden(tmp_path):
    _, pp, _ = make_project(tmp_path, state="judged")
    write_outputs(pp, 0, [out_row(0)])
    record_ratings(pp, 0, _ratings_file(tmp_path, [{"id": "g000", "rating": 1, "correction": "ok fixed"}]))
    row = read_jsonl(pp.source_dir("feedback") / "r000-ratings.jsonl")[0]
    assert row["messages"] == [{"role": "user", "content": golden_input(0)},
                               {"role": "assistant", "content": "ok fixed"}]


def test_record_ratings_validation(tmp_path):
    _, pp, _ = make_project(tmp_path, state="judged")
    write_outputs(pp, 0, [out_row(0), out_row(1)])
    bad = _ratings_file(tmp_path, [{"id": "g000", "rating": 6}, {"id": "nope", "rating": 3},
                                   {"rating": 3}, {"id": "g001", "rating": 2.5}, {"id": "g001", "rating": 3, "comment": 5}])
    with pytest.raises(FtmError) as e:
        record_ratings(pp, 0, bad)
    for needle in ("g000", "nope", "missing id", "2.5", "must be strings"):
        assert needle in e.value.message
    assert e.value.code == "BAD_RATINGS"
    assert not (pp.round_dir(0) / "ratings.jsonl").exists()
    with pytest.raises(FtmError) as e:
        record_ratings(pp, 0, _ratings_file(tmp_path, [], "empty.json"))
    assert e.value.code == "BAD_RATINGS"


def test_skip_veto_and_argument_errors(tmp_path):
    _, pp, _ = make_project(tmp_path, state="judged")
    write_outputs(pp, 0, [out_row(0)])
    with pytest.raises(FtmError) as e:
        record_ratings(pp, 0)
    assert e.value.code == "NO_RATINGS"
    with pytest.raises(FtmError) as e:
        record_ratings(pp, 0, tmp_path / "x.json", skip=True)
    assert e.value.code == "BAD_ARGS"
    rep = record_ratings(pp, 0, skip=True)
    assert rep["skipped"] and rep["total_rated"] == 0 and rep["mean_rating"] is None
    assert (pp.round_dir(0) / "ratings.jsonl").read_text(encoding="utf-8") == ""
    assert not (pp.round_dir(0) / "veto.json").exists()
    rep = record_ratings(pp, 0, veto=True)
    assert rep["veto"] and read_json(pp.round_dir(0) / "veto.json")["veto"] is True


def test_skip_keeps_existing_ratings_and_veto_with_file(tmp_path):
    _, pp, _ = make_project(tmp_path, state="judged")
    write_outputs(pp, 0, [out_row(0)])
    record_ratings(pp, 0, _ratings_file(tmp_path, [{"id": "g000", "rating": 3}]), veto=True)
    assert (pp.round_dir(0) / "veto.json").exists()
    rep = record_ratings(pp, 0, skip=True)
    assert rep["total_rated"] == 1 and rep["mean_rating"] == 3


def test_sample_shows_judge_evidence_with_the_ab_mapping(tmp_path):
    """Review ml#1: the rating sample shows only the candidate's output, so slot-labelled evidence needs the key."""
    from ftm.util import write_json
    _, pp, _ = make_project(tmp_path, state="judged")
    write_outputs(pp, 0, [out_row(i) for i in range(4)])
    write_judgments(pp, 0, [judgment(i, 2, 2, (4, 4), "champion", evidence="accuracy A: wrong owner")
                            for i in range(4)])
    write_json(pp.round_dir(0) / "judge" / "key.json",
               {"items": {f"g{i:03d}": {"A": "champion", "B": "candidate"} for i in range(4)}})
    items = sample_for_rating(pp, spec(), 0, k=2)["items"]
    assert items and all(i["judge_evidence"] == "[A=champion, B=candidate] accuracy A: wrong owner" for i in items)
