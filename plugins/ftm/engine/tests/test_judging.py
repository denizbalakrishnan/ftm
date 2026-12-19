from __future__ import annotations

import json

import pytest
from g_round_fixtures import make_project, out_row, spec, write_outputs

from ftm.judging import make_packets, parse_records_text, record_judgments, render_input
from ftm.util import FtmError, read_json, read_jsonl


def _setup_pairwise(tmp_path, n=12):
    _, pp, _ = make_project(tmp_path, round=1, champion_round=0)
    write_outputs(pp, 0, [out_row(i, output=f"champ {i}") for i in range(n)])
    write_outputs(pp, 1, [out_row(i, output=f"cand {i}", passed=(True, i % 2 == 0)) for i in range(n)])
    return pp


def _reply(packet_path, pref="A", acc=4):
    rows = []
    for it in read_jsonl(packet_path):
        row = {"id": it["id"], "scores_A": {"accuracy": acc, "style": 5}, "evidence": "fine"}
        if "B" in it:
            row.update({"scores_B": {"accuracy": 2, "style": 3}, "preference": pref})
        rows.append(row)
    return rows


# ---- helpers ------------------------------------------------------------------------------

def test_render_input_variants():
    assert render_input("hi") == "hi"
    assert render_input(None) == ""
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]
    assert render_input(msgs) == "q"
    multi = msgs + [{"role": "assistant", "content": "a"}, {"role": "user", "content": "q2"}]
    assert render_input({"messages": multi}) == "user: q\n\nassistant: a\n\nuser: q2"


def test_parse_records_text_formats():
    arr = [{"id": "a"}, {"id": "b"}]
    assert parse_records_text(json.dumps(arr)) == arr
    assert parse_records_text("```json\n" + json.dumps(arr) + "\n```") == arr
    assert parse_records_text('{"judgments": [{"id": "a"}]}') == [{"id": "a"}]
    assert parse_records_text('{"id": "a"}') == [{"id": "a"}]
    assert parse_records_text('{"id": "a"}\n\n{"id": "b"}\n') == arr
    assert parse_records_text("") == []
    with pytest.raises(FtmError) as e:
        parse_records_text('{"id": "a"}\n{oops')
    assert e.value.code == "BAD_JSON"


def test_parse_records_text_tolerates_prose_around_the_reply():
    arr = [{"id": "a", "scores_A": {"x": [1]}}, {"id": "b"}]
    pretty = json.dumps(arr, indent=2)
    assert parse_records_text("Here are my judgments:\n```json\n" + pretty + "\n```\nDone.") == arr
    assert parse_records_text("Scores below.\r\n```\r\n" + pretty + "\r\n```") == arr
    assert parse_records_text("Here you go: " + json.dumps(arr) + " (all items)") == arr
    # JSONL objects that contain arrays are not mistaken for one embedded array
    assert parse_records_text('{"id": "a", "v": [1]}\n{"id": "b", "v": [2]}') == [
        {"id": "a", "v": [1]}, {"id": "b", "v": [2]}]
    with pytest.raises(FtmError):
        parse_records_text("I could not judge these items.")


# ---- packets ------------------------------------------------------------------------------

def test_round0_packets_are_single_output_and_batched(tmp_path):
    _, pp, _ = make_project(tmp_path)
    write_outputs(pp, 0, [out_row(i) for i in range(25)])
    rep = make_packets(pp, spec(), 0, batch_size=10)
    assert rep["pairwise"] is False and rep["champion_round"] is None and rep["n_items"] == 25
    assert [len(read_jsonl(p)) for p in rep["packets"]] == [10, 10, 5]
    item = read_jsonl(rep["packets"][0])[0]
    assert set(item) == {"id", "input", "reference", "A", "checks", "task", "preferences", "rubric"}
    assert item["A"] == "ok note 0" and item["checks"] == {"max_chars": True, "starts_ok": True}
    assert [a["id"] for a in item["rubric"]] == ["accuracy", "style"]
    key = read_json(pp.round_dir(0) / "judge" / "key.json")
    assert key["items"]["g024"] == {"A": "candidate", "B": None, "packet": 3}
    # the judge instruction never points at the key and names the rubric ids
    for text in [rep["instruction"]] + [a["instruction"] for a in rep["assignments"]]:
        assert "key.json" not in text and "accuracy, style" in text and "scores_B" not in text
    assert rep["assignments"][1]["packet"] in rep["assignments"][1]["instruction"]


def test_pairwise_packets_are_seeded_and_map_back(tmp_path):
    pp = _setup_pairwise(tmp_path, n=40)
    rep = make_packets(pp, spec(), 1, batch_size=40)
    key1 = read_json(pp.round_dir(1) / "judge" / "key.json")["items"]
    items = read_jsonl(rep["packets"][0])
    slots = [k["A"] for k in key1.values()]
    assert 5 < slots.count("candidate") < 35  # both orders occur
    for it in items:
        cand_slot = "A" if key1[it["id"]]["A"] == "candidate" else "B"
        champ_slot = "B" if cand_slot == "A" else "A"
        assert it[cand_slot].startswith("cand ") and it[champ_slot].startswith("champ ")
        assert set(it["checks"]) == {"A", "B"}
    assert rep["pairwise"] is True and "scores_B" in rep["instruction"]
    # deterministic: same seed -> same mapping; different seed -> different mapping
    make_packets(pp, spec(), 1, batch_size=7)
    key2 = read_json(pp.round_dir(1) / "judge" / "key.json")["items"]
    assert {k: v["A"] for k, v in key1.items()} == {k: v["A"] for k, v in key2.items()}
    assert len(list((pp.round_dir(1) / "judge").glob("packet-*.jsonl"))) == 6  # stale packets removed
    make_packets(pp, spec(), 1, seed=7)
    key3 = read_json(pp.round_dir(1) / "judge" / "key.json")["items"]
    assert {k: v["A"] for k, v in key1.items()} != {k: v["A"] for k, v in key3.items()}


def test_make_packets_refuses_a_champion_evaluated_on_another_exam(tmp_path):
    from ftm.util import write_json
    _, pp, _ = make_project(tmp_path, round=1, champion_round=0)
    write_outputs(pp, 0, [out_row(i) for i in range(3)])
    write_outputs(pp, 1, [out_row(i) for i in range(3)] + [{**out_row(9), "id": "x000", "golden_set": "ext1"}])
    s1 = read_json(pp.round_dir(1) / "eval" / "summary.json")
    write_json(pp.round_dir(1) / "eval" / "summary.json", {**s1, "golden_versions": {"core": None, "ext1": "e" * 64}})
    with pytest.raises(FtmError) as e:
        make_packets(pp, spec(), 1)
    assert e.value.code == "GOLDEN_MISMATCH" and "re-judge" in e.value.hint  # no ext lock here: round 1 is off
    assert not (pp.round_dir(1) / "judge" / "key.json").exists()
    # same exam on both sides: a missing champion output keeps the single-output behaviour
    write_json(pp.round_dir(0) / "eval" / "summary.json",
               {**read_json(pp.round_dir(0) / "eval" / "summary.json"), "golden_versions": {"core": None, "ext1": "e" * 64}})
    assert make_packets(pp, spec(), 1)["missing_champion_outputs"] == ["x000"]


def test_item_missing_from_champion_gets_single_output(tmp_path):
    _, pp, _ = make_project(tmp_path, round=1, champion_round=0)
    write_outputs(pp, 0, [out_row(0)])
    write_outputs(pp, 1, [out_row(0), out_row(1)])
    rep = make_packets(pp, spec(), 1)
    assert rep["missing_champion_outputs"] == ["g001"]
    items = {i["id"]: i for i in read_jsonl(rep["packets"][0])}
    assert "B" in items["g000"] and "B" not in items["g001"]


def test_packets_errors(tmp_path):
    _, pp, _ = make_project(tmp_path, round=1, champion_round=0)
    with pytest.raises(FtmError) as e:
        make_packets(pp, spec(), 1)
    assert e.value.code == "NO_EVAL"
    write_outputs(pp, 1, [out_row(0)])
    with pytest.raises(FtmError) as e:
        make_packets(pp, spec(), 1)
    assert e.value.code == "NO_CHAMPION_OUTPUTS"
    with pytest.raises(FtmError):
        make_packets(pp, spec(), 1, batch_size=0)


# ---- recording ----------------------------------------------------------------------------

def test_record_maps_ab_back_to_candidate_and_champion(tmp_path):
    pp = _setup_pairwise(tmp_path, n=12)
    rep = make_packets(pp, spec(), 1, batch_size=12)
    key = read_json(pp.round_dir(1) / "judge" / "key.json")["items"]
    f = tmp_path / "res.json"
    f.write_text(json.dumps(_reply(rep["packets"][0], pref="A")), encoding="utf-8")
    out = record_judgments(pp, spec(), 1, f)
    assert out["complete"] and out["missing"] == [] and out["recorded"] == 12
    rows = {r["id"]: r for r in read_jsonl(pp.round_dir(1) / "judge" / "judgments.jsonl")}
    for item_id, slots in key.items():
        r = rows[item_id]
        if slots["A"] == "candidate":
            assert r["candidate_scores"] == {"accuracy": 4, "style": 5} and r["preference"] == "candidate"
        else:
            assert r["candidate_scores"] == {"accuracy": 2, "style": 3} and r["preference"] == "champion"
        assert set(r) == {"id", "candidate_scores", "champion_scores", "preference", "evidence"}


def test_record_incrementally_by_packet(tmp_path):
    pp = _setup_pairwise(tmp_path, n=12)
    rep = make_packets(pp, spec(), 1, batch_size=5)
    results = []
    for k, p in enumerate(rep["packets"], 1):
        f = tmp_path / f"r{k}.json"
        f.write_text("```json\n" + json.dumps(_reply(p, pref="tie")) + "\n```", encoding="utf-8")
        results.append(record_judgments(pp, spec(), 1, f))
    assert [r["complete"] for r in results] == [False, False, True]
    assert results[0]["missing_by_packet"] == {"packet-2.jsonl": 5, "packet-3.jsonl": 2}
    assert results[-1]["total_judged"] == 12
    # re-recording a packet is idempotent
    again = record_judgments(pp, spec(), 1, tmp_path / "r1.json")
    assert again["total_judged"] == 12 and len(read_jsonl(pp.round_dir(1) / "judge" / "judgments.jsonl")) == 12


def test_record_round0_jsonl_without_b(tmp_path):
    _, pp, _ = make_project(tmp_path)
    write_outputs(pp, 0, [out_row(i) for i in range(3)])
    rep = make_packets(pp, spec(), 0)
    f = tmp_path / "res.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in _reply(rep["packets"][0])), encoding="utf-8")
    out = record_judgments(pp, spec(), 0, f)
    assert out["complete"]
    row = read_jsonl(pp.round_dir(0) / "judge" / "judgments.jsonl")[0]
    assert row["champion_scores"] is None and row["preference"] is None


def test_record_reports_every_invalid_item_and_keeps_valid_ones(tmp_path):
    pp = _setup_pairwise(tmp_path, n=8)
    rep = make_packets(pp, spec(), 1)
    rows = _reply(rep["packets"][0])
    rows[0]["scores_A"]["accuracy"] = 6
    del rows[1]["scores_A"]["style"]
    rows[2]["scores_B"]["tone"] = 3
    rows[3]["preference"] = "C"
    rows[4] = {**rows[4], "id": "zzz"}
    rows.append(dict(rows[5]))  # duplicate id
    rows.append("nonsense")
    f = tmp_path / "bad.json"
    f.write_text(json.dumps(rows), encoding="utf-8")
    with pytest.raises(FtmError) as e:
        record_judgments(pp, spec(), 1, f)
    msg = e.value.message
    for needle in ("g000", "6", "missing rubric axis 'style'", "unknown rubric axes ['tone']",
                   "must be A, B or tie", "zzz", "judged twice", "not a JSON object"):
        assert needle in msg, needle
    assert e.value.code == "BAD_JUDGMENTS" and e.value.retryable
    saved = {r["id"] for r in read_jsonl(pp.round_dir(1) / "judge" / "judgments.jsonl")}
    assert saved == {"g006", "g007"}
    # allow_partial: no raise, invalid listed, round counts as complete
    out = record_judgments(pp, spec(), 1, f, allow_partial=True)
    assert out["complete"] and out["partial"] and len(out["invalid"]) >= 7


def test_record_numeric_strings_and_case_insensitive_preference(tmp_path):
    pp = _setup_pairwise(tmp_path, n=1)
    rep = make_packets(pp, spec(), 1)
    rows = _reply(rep["packets"][0])
    rows[0]["scores_A"] = {"accuracy": "4", "style": 3.0}
    rows[0]["preference"] = "TIE"
    f = tmp_path / "r.json"
    f.write_text(json.dumps(rows), encoding="utf-8")
    record_judgments(pp, spec(), 1, f)
    row = read_jsonl(pp.round_dir(1) / "judge" / "judgments.jsonl")[0]
    assert row["preference"] == "tie"
    a_scores = {"accuracy": 4, "style": 3}
    assert a_scores in (row["candidate_scores"], row["champion_scores"])
    assert all(isinstance(v, int) for v in a_scores.values())


def test_record_errors(tmp_path):
    _, pp, _ = make_project(tmp_path)
    write_outputs(pp, 0, [out_row(0)])
    f = tmp_path / "r.json"
    f.write_text("[]", encoding="utf-8")
    with pytest.raises(FtmError) as e:
        record_judgments(pp, spec(), 0, f)
    assert e.value.code == "NO_PACKETS"
    make_packets(pp, spec(), 0)
    with pytest.raises(FtmError) as e:
        record_judgments(pp, spec(), 0, f)
    assert e.value.code == "BAD_JUDGMENTS"
    with pytest.raises(FtmError) as e:
        record_judgments(pp, spec(), 0, tmp_path / "nope.json")
    assert e.value.code == "NO_FILE"


# ---- unblinding the evidence text (review ml#1) -------------------------------------------------

def test_recorded_evidence_carries_the_ab_mapping(tmp_path):
    pp = _setup_pairwise(tmp_path, n=12)
    rep = make_packets(pp, spec(), 1, batch_size=12)
    key = read_json(pp.round_dir(1) / "judge" / "key.json")["items"]
    assert {v["A"] for v in key.values()} == {"candidate", "champion"}  # both orders occur
    reply = _reply(rep["packets"][0])
    for r in reply:
        r["evidence"] = "accuracy A: invented a date; B: fine"
    f = tmp_path / "res.json"
    f.write_text(json.dumps(reply), encoding="utf-8")
    record_judgments(pp, spec(), 1, f)
    for r in read_jsonl(pp.round_dir(1) / "judge" / "judgments.jsonl"):
        slots = key[r["id"]]
        assert r["evidence"] == f"[A={slots['A']}, B={slots['B']}] accuracy A: invented a date; B: fine"
    # recording the same file again never double-prefixes
    record_judgments(pp, spec(), 1, f)
    assert all(r["evidence"].count("[A=") == 1 for r in read_jsonl(pp.round_dir(1) / "judge" / "judgments.jsonl"))


def test_unblind_helpers():
    from ftm.judging import unblind_evidence, unblinded_judgments
    assert unblind_evidence("A is wrong", {"A": "champion", "B": "candidate"}) == "[A=champion, B=candidate] A is wrong"
    assert unblind_evidence("ok", {"A": "candidate", "B": None}) == "[A=candidate] ok"
    assert unblind_evidence("", {"A": "candidate", "B": None}) == ""
    assert unblind_evidence({"accuracy": "A off"}, None).startswith('[A/B mapping unknown] {"accuracy"')
    legacy = {"g1": {"id": "g1", "evidence": "accuracy A: bad"}}
    out = unblinded_judgments(legacy, {"g1": {"A": "champion", "B": "candidate"}})
    assert out["g1"]["evidence"] == "[A=champion, B=candidate] accuracy A: bad"
    assert legacy["g1"]["evidence"] == "accuracy A: bad"  # input untouched
