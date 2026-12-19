import json
import random

import pytest

from ftm import defaults
from ftm.data import (
    add_data,
    build_round_data,
    data_stats,
    dedupe_key,
    freeze_golden,
    golden_status,
    jaccard,
    load_golden,
    normalize_record,
    percentile,
    select_golden,
    strip_think,
    word_ngrams,
)
from ftm.paths import ProjectPaths
from ftm.spec import SPEC_TEMPLATE, Spec, parse_spec_text
from ftm.util import FtmError, append_jsonl, read_json, read_jsonl, sha256_file

_rng = random.Random(7)


def words(n=12):
    return " ".join(f"w{_rng.randint(0, 10**9)}" for _ in range(n))


def text_spec(system="Be brief."):
    return Spec.from_dict({
        "name": "demo", "task": "Answer briefly.", "system_prompt": system,
        "acceptance_criteria": [
            {"id": f"AC-00{i}", "description": "d", "verify": "judge", "metric": "quality", "threshold": 0.5}
            for i in range(1, 4)
        ],
        "rubric": [{"id": "accuracy", "description": "correct"}],
    }).validate()


def json_spec():
    return parse_spec_text(SPEC_TEMPLATE)


@pytest.fixture
def pp(tmp_path):
    p = ProjectPaths(tmp_path / "projects" / "demo")
    p.root.mkdir(parents=True)
    return p


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join((r if isinstance(r, str) else json.dumps(r)) + "\n" for r in rows), encoding="utf-8")
    return path


def io_rows(n):
    return [{"input": f"notes {words()}", "output": f"answer {words(4)}"} for _ in range(n)]


# ---- normalize_record ------------------------------------------------------------------
def test_normalize_formats():
    m = normalize_record({"messages": [{"role": "user", "content": " hi "}, {"role": "assistant", "content": "yo\r\n"}]},
                         "real")
    assert m["messages"] == [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]
    assert m["source"] == "real" and m["id"] is None and m["meta"] == {}

    pc = normalize_record({"prompt": "p", "completion": "c", "id": "x-1", "tags": "edge"}, "synthetic")
    assert [x["role"] for x in pc["messages"]] == ["user", "assistant"]
    assert pc["id"] == "x-1" and pc["meta"]["tags"] == ["edge"]

    io = normalize_record({"input": "i", "output": {"items": []}, "system": "S"}, "real")
    assert io["messages"][0] == {"role": "system", "content": "S"}
    assert io["messages"][-1]["content"] == '{"items": []}'

    alp = normalize_record({"instruction": "Summarise", "input": "text", "output": "sum"}, "real")
    assert alp["messages"][0]["content"] == "Summarise\n\ntext"

    sg = normalize_record({"conversations": [{"from": "human", "value": "q"}, {"from": "gpt", "value": "a"}]}, "real")
    assert [x["role"] for x in sg["messages"]] == ["user", "assistant"]

    parts = normalize_record({"messages": [{"role": "user", "content": [{"type": "text", "text": "a"},
                                                                         {"type": "text", "text": "b"}]},
                                           {"role": "assistant", "content": "c"}]}, "real")
    assert parts["messages"][0]["content"] == "ab"

    conv_prompt = normalize_record({"prompt": [{"role": "user", "content": "q"}],
                                    "completion": [{"role": "assistant", "content": "a"}]}, "real")
    assert len(conv_prompt["messages"]) == 2


def test_normalize_strips_think_and_injects_system():
    r = normalize_record({"input": "q", "output": "<think>\nhmm\n</think>\n\n answer"}, "real", default_system="SYS")
    assert r["messages"] == [{"role": "system", "content": "SYS"}, {"role": "user", "content": "q"},
                             {"role": "assistant", "content": "answer"}]
    r = normalize_record({"input": "q", "output": "reasoning</think>answer"}, "real")
    assert r["messages"][-1]["content"] == "answer"
    assert strip_think("<think></think>x<think>y</think> z") == "xz"


@pytest.mark.parametrize("obj,needle", [
    ([1, 2], "not a JSON object"),
    ({"foo": 1}, "unrecognised row"),
    ({"input": "q", "output": "  "}, "is empty"),
    ({"input": "q", "output": None}, "no text content"),
    ({"input": "q", "output": "<think>never closed"}, "unclosed <think>"),
    ({"input": "q <|im_end|>", "output": "a"}, "special token"),
    ({"messages": [{"role": "user", "content": "q"}]}, "last message must be the assistant"),
    ({"messages": [{"role": "assistant", "content": "a"}]}, "first non-system message must be from the user"),
    ({"messages": [{"role": "user", "content": "q"}, {"role": "system", "content": "s"},
                   {"role": "assistant", "content": "a"}]}, "only allowed as the first"),
    ({"messages": [{"role": "user", "content": "q"}, {"role": "user", "content": "q2"},
                   {"role": "assistant", "content": "a"}]}, "two consecutive user"),
    ({"messages": [{"role": "tool", "content": "q"}, {"role": "assistant", "content": "a"}]}, "role 'tool'"),
    ({"messages": "nope"}, "must be a list"),
    ({"messages": []}, "no messages"),
])
def test_normalize_rejects(obj, needle):
    reason = normalize_record(obj, "real")
    assert isinstance(reason, str) and needle in reason


def test_dedupe_key_and_ngrams():
    a = [{"role": "user", "content": "Hello   World"}, {"role": "assistant", "content": "x"}]
    b = [{"role": "system", "content": "s"}, {"role": "user", "content": "hello world\n"},
         {"role": "assistant", "content": "different"}]
    assert dedupe_key(a) == dedupe_key(b)
    assert word_ngrams("a b c") == {("a", "b", "c")}
    assert len(word_ngrams("a b c d e f g")) == 3
    assert jaccard(word_ngrams("a b c d e f"), word_ngrams("a b c d e f")) == 1.0
    assert jaccard(set(), {("a",)}) == 0.0
    assert percentile([5, 1, 3], 50) == 3 and percentile([1, 2, 3, 4], 99) == 4


def test_select_golden_share_stratified_deterministic():
    rows = ([{"id": f"r{i}", "source": "real", "_file": f"real/f{i % 2}.jsonl"} for i in range(30)]
            + [{"id": f"s{i}", "source": "synthetic", "_file": "synthetic/s.jsonl"} for i in range(30)])
    chosen = select_golden(rows, 40, seed=1)
    assert len(chosen) == 40
    real = [r for r in chosen if r["source"] == "real"]
    assert len(real) == 28
    assert sum(r["_file"] == "real/f0.jsonl" for r in real) == 14
    assert [r["id"] for r in chosen] == [r["id"] for r in select_golden(rows, 40, seed=1)]
    assert [r["id"] for r in chosen] != [r["id"] for r in select_golden(rows, 40, seed=2)]
    # synthetic short -> top up with real
    few_syn = rows[:30] + rows[30:33]
    chosen = select_golden(few_syn, 20, seed=1)
    assert len(chosen) == 20 and sum(r["source"] == "synthetic" for r in chosen) == 3


# ---- add_data ------------------------------------------------------------------------------
def test_add_jsonl_reports_invalid_lines_and_dedupes(pp, tmp_path):
    rows = io_rows(3)
    src = write_jsonl(tmp_path / "in" / "My Notes.jsonl",
                      [rows[0], "{not json", {"input": "q", "output": ""}, rows[1], rows[0], rows[2]])
    rep = add_data(pp, text_spec(), src, "real")
    assert rep["added"] == 3
    assert [(i["line"], i["reason"]) for i in rep["invalid"]] == [
        (2, "invalid JSON (Expecting property name enclosed in double quotes at column 2)"),
        (3, "message 1 (assistant) is empty")]
    assert rep["duplicates"] == [{"file": "My Notes.jsonl", "line": 5, "duplicate_of": "real-my-notes-0001"}]
    stored = read_jsonl(pp.data / "real" / "my-notes.jsonl")
    assert [r["id"] for r in stored] == ["real-my-notes-0001", "real-my-notes-0002", "real-my-notes-0003"]
    assert stored[0]["meta"]["origin"] == "My Notes.jsonl" and stored[0]["source"] == "real"

    # re-adding the same file: everything is a duplicate, nothing is lost or rewritten
    rep2 = add_data(pp, text_spec(), src, "real")
    assert rep2["added"] == 0 and rep2["duplicate_count"] == 4
    # new rows into the same stem are appended with fresh ids
    src2 = write_jsonl(tmp_path / "in2" / "my notes.jsonl", io_rows(1))
    add_data(pp, text_spec(), src2, "real")
    assert [r["id"] for r in read_jsonl(pp.data / "real" / "my-notes.jsonl")][-1] == "real-my-notes-0004"


def test_add_csv_folder_and_round_ids(pp, tmp_path):
    folder = tmp_path / "drop"
    folder.mkdir()
    (folder / "a.csv").write_text('Input,Output,system\n"multi\nline ' + words() + '",out1,\n' + words()
                                  + ",out2,Custom sys\n", encoding="utf-8")
    write_jsonl(folder / "sub" / "b.jsonl", [{"prompt": words(), "completion": "c"}])
    (folder / "readme.txt").write_text("x")
    (folder / ".hidden.jsonl").write_text("garbage")
    rep = add_data(pp, None, folder, "synthetic", round=2)
    assert rep["added"] == 3
    assert rep["skipped_files"] and rep["skipped_files"][0].endswith("readme.txt")
    a = read_jsonl(pp.data / "synthetic" / "a.jsonl")
    assert [r["id"] for r in a] == ["syn-r002-0001", "syn-r002-0002"]
    assert a[0]["messages"][0]["content"].startswith("multi\nline")
    assert a[1]["messages"][0] == {"role": "system", "content": "Custom sys"}
    assert a[0]["meta"]["round"] == 2
    b = read_jsonl(pp.data / "synthetic" / "b.jsonl")
    assert b[0]["id"] == "syn-r002-0003"


def test_add_cross_file_dedupe_and_id_collision(pp, tmp_path):
    r = io_rows(1)[0]
    add_data(pp, None, write_jsonl(tmp_path / "one.jsonl", [r]), "real")
    rep = add_data(pp, None, write_jsonl(tmp_path / "two.jsonl", [{**r, "output": "other"}]), "synthetic")
    assert rep["added"] == 0 and rep["duplicates"][0]["duplicate_of"] == "real-one-0001"
    rep = add_data(pp, None, write_jsonl(tmp_path / "three.jsonl",
                                         [{"id": "real-one-0001", **io_rows(1)[0]}]), "real")
    assert rep["renamed_ids"] == 1
    assert read_jsonl(pp.data / "real" / "three.jsonl")[0]["id"] == "real-three-0001"


def test_add_failures(pp, tmp_path):
    with pytest.raises(FtmError) as e:
        add_data(pp, None, tmp_path / "missing.jsonl", "real")
    assert e.value.code == "NO_DATA_FILES"
    bad = tmp_path / "x.parquet"
    bad.write_text("x")
    with pytest.raises(FtmError) as e:
        add_data(pp, None, bad, "real")
    assert e.value.code == "BAD_DATA_FORMAT"
    allbad = write_jsonl(tmp_path / "bad.jsonl", ["{oops", {"foo": 1}])
    with pytest.raises(FtmError) as e:
        add_data(pp, None, allbad, "real")
    assert e.value.code == "BAD_DATA" and "bad.jsonl:1" in e.value.message
    assert not (pp.data / "real" / "bad.jsonl").exists()
    csv_bad = tmp_path / "c.csv"
    csv_bad.write_text("question,answer\nq,a\n", encoding="utf-8")
    with pytest.raises(FtmError) as e:
        add_data(pp, None, csv_bad, "real")
    assert "input" in e.value.message
    with pytest.raises(FtmError) as e:
        add_data(pp, None, allbad, "golden")
    assert e.value.code == "BAD_SOURCE"
    empty = tmp_path / "emptydir"
    empty.mkdir()
    with pytest.raises(FtmError):
        add_data(pp, None, empty, "real")


def test_add_warns_on_bad_json_targets(pp, tmp_path):
    good = {"items": [{"task": "t", "owner": None, "due": None, "priority": "low"}]}
    src = write_jsonl(tmp_path / "j.jsonl", [
        {"input": words(), "output": good},
        {"input": words(), "output": "not json"},
        {"input": words(), "output": {"items": [{"task": 1}]}},
    ])
    rep = add_data(pp, json_spec(), src, "real")
    assert rep["added"] == 3
    assert "invalid_json_target" in rep["warnings"][0] and "schema_mismatch" in rep["warnings"][0]


# ---- golden --------------------------------------------------------------------------------
def seed_data(pp, tmp_path, real=30, syn=40, fb=5):
    add_data(pp, None, write_jsonl(tmp_path / "src" / "real_a.jsonl", io_rows(real // 2)), "real")
    add_data(pp, None, write_jsonl(tmp_path / "src" / "real_b.jsonl", io_rows(real - real // 2)), "real")
    if syn:
        add_data(pp, None, write_jsonl(tmp_path / "src" / "gen.jsonl", io_rows(syn)), "synthetic", round=0)
    if fb:
        add_data(pp, None, write_jsonl(tmp_path / "src" / "fix.jsonl", io_rows(fb)), "feedback")


def test_freeze_golden(pp, tmp_path):
    seed_data(pp, tmp_path)
    rep = freeze_golden(pp, text_spec())
    assert rep["count"] == defaults.GOLDEN_SIZE
    assert rep["by_source"] == {"real": 28, "synthetic": 12}
    assert set(rep["by_file"]) == {"real/real_a.jsonl", "real/real_b.jsonl", "synthetic/gen.jsonl"}
    lock = read_json(pp.golden_lock)
    assert lock["sha256"] == sha256_file(pp.golden) and lock["count"] == 40 and len(lock["ids"]) == 40
    golden = load_golden(pp)
    assert all(g["source"] != "feedback" for g in golden)
    assert set(golden[0]) == {"id", "messages", "source", "meta", "golden_set"} and golden[0]["golden_set"] == "core"
    assert set(read_jsonl(pp.golden)[0]) == {"id", "messages", "source", "meta"}
    assert golden_status(pp)["intact"] is True

    with pytest.raises(FtmError) as e:
        freeze_golden(pp, text_spec())
    assert e.value.code == "GOLDEN_FROZEN"
    rep2 = freeze_golden(pp, text_spec(), size=20, seed=3, force=True)
    assert rep2["count"] == 20 and any("not comparable" in w for w in rep2["warnings"])


def test_freeze_golden_refuses_small_and_warns_no_real(pp, tmp_path):
    add_data(pp, None, write_jsonl(tmp_path / "s.jsonl", io_rows(defaults.GOLDEN_MIN - 1)), "synthetic")
    add_data(pp, None, write_jsonl(tmp_path / "f.jsonl", io_rows(10)), "feedback")  # never eligible
    with pytest.raises(FtmError) as e:
        freeze_golden(pp, None)
    assert e.value.code == "NOT_ENOUGH_DATA"
    add_data(pp, None, write_jsonl(tmp_path / "s2.jsonl", io_rows(1)), "synthetic")
    rep = freeze_golden(pp, None)
    assert rep["count"] == defaults.GOLDEN_MIN
    assert any("no real rows" in w for w in rep["warnings"])
    assert any("remain for training" in w for w in rep["warnings"])


def test_freeze_golden_skips_invalid_json_references(pp, tmp_path):
    good = {"items": [{"task": "t", "owner": None, "due": None, "priority": "low"}]}
    rows = [{"input": words(), "output": good} for _ in range(12)] + [{"input": words(), "output": "nope"}] * 1
    add_data(pp, json_spec(), write_jsonl(tmp_path / "r.jsonl", rows), "real")
    rep = freeze_golden(pp, json_spec())
    assert rep["count"] == 12 and any("not valid for the JSON spec" in w for w in rep["warnings"])


def test_load_golden_detects_tampering(pp, tmp_path):
    with pytest.raises(FtmError) as e:
        load_golden(pp)
    assert e.value.code == "NO_GOLDEN"
    seed_data(pp, tmp_path)
    freeze_golden(pp, None)
    with open(pp.golden, "a", encoding="utf-8") as f:
        f.write(json.dumps({"id": "sneaky", "messages": []}) + "\n")
    with pytest.raises(FtmError) as e:
        load_golden(pp)
    assert e.value.code == "GOLDEN_TAMPERED"
    assert golden_status(pp)["intact"] is False
    pp.golden.unlink()
    with pytest.raises(FtmError) as e:
        load_golden(pp)
    assert e.value.code == "GOLDEN_TAMPERED"


def test_add_after_freeze_rejects_golden_copies(pp, tmp_path):
    seed_data(pp, tmp_path)
    freeze_golden(pp, None)
    g = load_golden(pp)[0]
    rep = add_data(pp, None, write_jsonl(tmp_path / "leak.jsonl", [{"messages": g["messages"]}]), "synthetic")
    assert rep["added"] == 0 and rep["duplicates"][0]["duplicate_of"].startswith("golden:")


# ---- build -----------------------------------------------------------------------------------
def test_build_round_data(pp, tmp_path):
    seed_data(pp, tmp_path)
    freeze_golden(pp, None)
    golden = load_golden(pp)
    golden_ids = {g["id"] for g in golden}
    gtext = golden[0]["messages"][0]["content"]
    # near-golden paraphrase (one word changed at the end) and an exact copy hidden in another file
    near = {"input": gtext + " extra", "output": "x"}
    write_jsonl(pp.data / "synthetic" / "manual.jsonl", [
        {**normalize_record(near, "synthetic"), "id": "syn-manual-1"},
        {"id": "syn-manual-2", "messages": [{"role": "user", "content": gtext.upper()},
                                            {"role": "assistant", "content": "y"}]},
        {"id": "syn-manual-3", "messages": [{"role": "user", "content": "unique " + words()},
                                            {"role": "system", "content": "late system"}]},
        "{broken",
    ])
    # MCP usage corrections: one usable, one pointing at a missing usage entry, one superseded
    append_jsonl(pp.usage, {"id": "out-1", "prompt": "usage prompt " + words(), "system": None, "output": "bad"})
    append_jsonl(pp.usage_ratings, {"output_id": "out-1", "rating": 2, "correction": "first fix"})
    append_jsonl(pp.usage_ratings, {"output_id": "out-1", "rating": 2, "correction": "better fix"})
    append_jsonl(pp.usage_ratings, {"output_id": "ghost", "rating": 1, "correction": "z"})
    append_jsonl(pp.usage_ratings, {"output_id": "out-1", "rating": 5, "comment": "no correction"})

    spec = text_spec(system="Be brief.")
    m = build_round_data(pp, spec, 1)
    train = read_jsonl(pp.round_dir(1) / "train.jsonl")
    ids = {r["id"] for r in train}
    assert not ids & golden_ids
    assert "syn-manual-1" not in ids and "syn-manual-2" not in ids
    assert m["rows"] == len(train) == 30 + 40 + 5 - 40 + 1
    assert m["counts_by_source"] == {"real": sum(r["source"] == "real" for r in train),
                                     "synthetic": sum(r["source"] == "synthetic" for r in train),
                                     "feedback": 6}
    fb = next(r for r in train if r["id"] == "fb-usage-out-1")
    assert fb["messages"] == [{"role": "system", "content": "Be brief."},
                              {"role": "user", "content": fb["messages"][1]["content"]},
                              {"role": "assistant", "content": "better fix"}]
    assert fb["meta"]["tags"] == ["correction"]
    assert all(r["messages"][0] == {"role": "system", "content": "Be brief."} for r in train)
    assert m["system_prompt_injected"] == len(train)
    reasons = m["dropped_counts"]
    assert reasons["near_golden"] == 1 and reasons["golden_duplicate"] == 1
    assert reasons["usage_not_found"] == 1 and reasons["invalid"] == 2
    near_drop = next(d for d in m["dropped"] if d["reason"] == "near_golden")
    assert near_drop["golden_id"] == golden[0]["id"] and near_drop["similarity"] >= defaults.NEAR_GOLDEN_JACCARD
    assert m["sha256"] == sha256_file(pp.round_dir(1) / "train.jsonl")
    assert m["golden_sha256"] == read_json(pp.golden_lock)["sha256"]
    te = m["token_estimate"]
    assert te["method"] == "chars/3.5" and 0 < te["p50"] <= te["p99"] <= te["max"]
    assert read_json(pp.round_dir(1) / "data_manifest.json")["rows"] == m["rows"]
    assert any(f"< {defaults.MIN_TRAIN_ROWS}" in w for w in m["warnings"])


def test_build_real_repeat_upweights_only_kept_real_rows(pp, tmp_path):
    seed_data(pp, tmp_path, fb=0)
    freeze_golden(pp, None)
    golden_ids = set(read_json(pp.golden_lock)["ids"])
    base = build_round_data(pp, text_spec(), 1)
    assert base["real_repeat"] == 1 and base["unique_rows"] == base["rows"]
    m = build_round_data(pp, text_spec(), 2, real_repeat=3)
    train = read_jsonl(pp.round_dir(2) / "train.jsonl")
    real = [r for r in train if r["source"] == "real"]
    orig = [r for r in real if "#rep" not in r["id"]]
    assert len(real) == 3 * len(orig) == 3 * base["counts_by_source"]["real"]
    assert m["counts_by_source"]["synthetic"] == base["counts_by_source"]["synthetic"]
    assert {r["id"] for r in real} == {r["id"] + s for r in orig for s in ("", "#rep2", "#rep3")}
    # copies are exact (same messages) and never resurrect a golden row
    by_id = {r["id"]: r for r in train}
    assert all(by_id[r["id"] + "#rep3"]["messages"] == r["messages"] for r in orig)
    assert not {r["id"].split("#")[0] for r in train} & golden_ids
    assert m["unique_rows"] == base["rows"] and m["rows"] == base["rows"] + 2 * len(orig)
    assert m["real_repeat"] == 3 and m["real_share"] == round(len(real) / len(train), 3)
    assert build_round_data(pp, text_spec(), 3, real_repeat=99)["real_repeat"] == 5  # clamped


def test_build_real_repeat_weighs_feedback_and_never_counts_copies_as_examples(pp, tmp_path):
    seed_data(pp, tmp_path)  # 30 real, 40 synthetic, 5 feedback; golden takes 28 real + 12 synthetic
    freeze_golden(pp, None)
    base = build_round_data(pp, text_spec(), 1)
    m = build_round_data(pp, text_spec(), 2, real_repeat=5)
    src, b = m["counts_by_source"], base["counts_by_source"]
    assert src["feedback"] == 5 * b["feedback"] and src["real"] == 5 * b["real"]
    assert src["synthetic"] == b["synthetic"]
    # per-file counts add up to the rows written, copies included
    assert sum(m["counts_by_file"].values()) == m["rows"] > m["unique_rows"] == base["rows"]
    # copies push `rows` past the minimum, but the pool is still too small: warn on distinct examples
    assert m["rows"] >= defaults.MIN_TRAIN_ROWS > m["unique_rows"]
    assert any(f"Only {m['unique_rows']} training rows" in w for w in m["warnings"])


def test_build_dedupes_with_feedback_priority_and_tokenizer_fn(pp, tmp_path):
    seed_data(pp, tmp_path, fb=0)
    freeze_golden(pp, None)
    train_real = next(r for r in read_jsonl(pp.data / "real" / "real_a.jsonl")
                      if r["id"] not in set(read_json(pp.golden_lock)["ids"]))
    write_jsonl(pp.data / "feedback" / "fix.jsonl",
                [{"id": "fb-fix-1", "messages": [train_real["messages"][0],
                                                 {"role": "assistant", "content": "corrected"}]}])
    m = build_round_data(pp, text_spec(system=""), 2, approx_tokens_fn=lambda s: 7)
    train = read_jsonl(pp.round_dir(2) / "train.jsonl")
    assert "fb-fix-1" in {r["id"] for r in train} and train_real["id"] not in {r["id"] for r in train}
    dup = next(d for d in m["dropped"] if d["reason"] == "duplicate")
    assert dup["id"] == train_real["id"] and dup["duplicate_of"] == "fb-fix-1"
    assert m["token_estimate"] == {"method": "tokenizer", "p50": 7, "p99": 7, "max": 7, "mean": 7.0,
                                   "total": 7 * len(train)}
    assert m["system_prompt_injected"] == 0 and train[0]["messages"][0]["role"] == "user"


def test_build_json_spec_drops_bad_targets(pp, tmp_path):
    good = {"items": [{"task": "t", "owner": None, "due": None, "priority": "low"}]}
    rows = [{"input": words(), "output": good} for _ in range(20)]
    add_data(pp, json_spec(), write_jsonl(tmp_path / "r.jsonl", rows), "real")
    add_data(pp, json_spec(), write_jsonl(tmp_path / "bad.jsonl", [{"input": words(), "output": "prose"}]),
             "synthetic")
    freeze_golden(pp, json_spec(), size=12)
    m = build_round_data(pp, json_spec(), 1)
    assert m["dropped_counts"]["invalid_json_target"] == 1 and m["rows"] == 8


def test_build_failures(pp, tmp_path):
    with pytest.raises(FtmError) as e:
        build_round_data(pp, text_spec(), 0)
    assert e.value.code == "BAD_ROUND"
    with pytest.raises(FtmError) as e:
        build_round_data(pp, text_spec(), 1)
    assert e.value.code == "NO_GOLDEN"
    add_data(pp, None, write_jsonl(tmp_path / "s.jsonl", io_rows(defaults.GOLDEN_MIN)), "real")
    freeze_golden(pp, None)
    with pytest.raises(FtmError) as e:
        build_round_data(pp, text_spec(), 1)
    assert e.value.code == "NO_TRAIN_DATA"


# ---- stats ---------------------------------------------------------------------------------
def test_data_stats(pp, tmp_path):
    s = data_stats(pp)
    assert s["total_rows"] == 0 and s["golden"]["frozen"] is False
    assert any("No real data" in w for w in s["warnings"])
    assert any(f"at least {defaults.GOLDEN_MIN}" in w for w in s["warnings"])

    seed_data(pp, tmp_path)
    write_jsonl(pp.data / "real" / "hand.jsonl", ["{bad", {"messages": []}])
    append_jsonl(pp.usage, {"id": "o", "prompt": "p " + words(), "output": "x"})
    append_jsonl(pp.usage_ratings, {"output_id": "o", "rating": 1, "correction": "y"})
    s = data_stats(pp)
    assert s["by_source"] == {"real": 30, "synthetic": 40, "feedback": 5}
    assert s["by_file"]["real/real_a.jsonl"] == 15
    assert s["invalid_count"] == 2 and s["pending_corrections"] == 1
    assert any("freeze-golden" in w for w in s["warnings"])
    assert s["train_pool"]["rows"] == 76

    freeze_golden(pp, None)
    s = data_stats(pp)
    assert s["golden"]["frozen"] and s["golden"]["intact"] and s["golden"]["count"] == 40
    assert s["train_pool"]["rows"] == 36 and s["train_pool"]["dropped_counts"]["golden"] == 40
    assert any("at least 50" in w for w in s["warnings"])


# ---- review fixes: file decoding is all-or-nothing; JSONL splits only on real newlines ----------
def test_non_utf8_csv_is_not_half_imported(pp, tmp_path):
    lines = ["input,output"] + [f"question {i} {words(4)},answer {i}" for i in range(600)]
    lines[500] = "caf\xe9 question,answer"  # cp1252 byte deep in the file (Excel's default CSV)
    src = tmp_path / "excel.csv"
    src.write_bytes(("\r\n".join(lines) + "\r\n").encode("cp1252"))
    with pytest.raises(FtmError) as ei:
        add_data(pp, None, src, "real")
    assert ei.value.code == "BAD_DATA" and "not UTF-8" in ei.value.message and ":501:" in ei.value.message
    assert not list((pp.data / "real").glob("*.jsonl")) if (pp.data / "real").exists() else True


def test_jsonl_with_unicode_line_separator_in_content(pp, tmp_path):
    src = tmp_path / "u.jsonl"
    rows = [{"input": f"line one\u2028line two {words()}", "output": "ok\u0085fine"} for _ in range(2)]
    src.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    rep = add_data(pp, None, src, "real")
    assert rep["added"] == 2 and rep["invalid_count"] == 0


def test_near_golden_catches_short_and_punctuation_variants():
    """Review ml#2: short golden inputs and punctuation/case/order variants are near-golden."""
    from ftm.data import _GoldenIndex, near_golden_n
    assert word_ngrams("Cancel my order, please!", 5) == word_ngrams("cancel my order please", 5)
    assert [near_golden_n(k) for k in (1, 2, 3, 4, 5, 9)] == [1, 1, 2, 2, 5, 5]
    long_golden = "The quarterly report must be sent to Anna by Friday afternoon, she said."
    ix = _GoldenIndex([{"messages": [{"role": "user", "content": "cancel my order please"}]},
                       {"messages": [{"role": "user", "content": long_golden}]}])
    for near in ("please cancel my order", "cancel my order please now", "Cancel my order, please!",
                 "CANCEL MY ORDER PLEASE.", long_golden.upper().replace(",", ";")):
        assert ix.max_similarity(near)[0] >= defaults.NEAR_GOLDEN_JACCARD, near
    assert ix.max_similarity("Cancel my order, please!") == (1.0, 0)
    for other in ("where is my parcel", "cancel my subscription please", "turn the lights on",
                  "the quarterly report must go to anna by friday", ""):
        assert ix.max_similarity(other)[0] < defaults.NEAR_GOLDEN_JACCARD, other


def test_build_leaves_out_synthetic_rows_of_rejected_rounds(pp, tmp_path):
    from ftm.data import data_stats, rejected_rounds
    seed_data(pp, tmp_path, real=30, syn=40, fb=5)
    freeze_golden(pp, None, size=12)
    add_data(pp, None, write_jsonl(tmp_path / "src" / "r2.jsonl", io_rows(10)), "synthetic", round=2)
    add_data(pp, None, write_jsonl(tmp_path / "src" / "r2real.jsonl", io_rows(4)), "real", round=2)
    spec = text_spec()
    before = build_round_data(pp, spec, 3)["rows"]
    (pp.round_dir(2)).mkdir(parents=True, exist_ok=True)
    (pp.round_dir(2) / "decision.json").write_text(json.dumps({"round": 2, "accepted": False}), encoding="utf-8")
    assert rejected_rounds(pp) == {2}
    m = build_round_data(pp, spec, 3)
    assert m["rows"] == before - 10  # the 10 synthetic rows go; the 4 real rows of that round stay
    assert m["dropped_counts"]["rejected_round"] == 10
    assert all(d["round"] == 2 for d in m["dropped"] if d["reason"] == "rejected_round")
    assert data_stats(pp)["train_pool"]["dropped_counts"]["rejected_round"] == 10


# ---- golden extensions ---------------------------------------------------------------------
def ext_item(i, text=None, source="real", answer=None, system=None):
    msgs = [{"role": "user", "content": text or f"exam {words(14)}"},
            {"role": "assistant", "content": answer or f"answer {i}"}]
    if system:
        msgs.insert(0, {"role": "system", "content": system})
    return {"id": f"ext-{i:03d}", "messages": msgs, "source": source, "meta": {"author": "blind"}}


def frozen(pp, tmp_path, size=12):
    seed_data(pp, tmp_path)
    freeze_golden(pp, None, size=size)


def test_extend_golden_locks_separately_and_never_touches_core(pp, tmp_path):
    from ftm.data import extend_golden, golden_versions
    frozen(pp, tmp_path)
    core_bytes, lock_bytes = pp.golden.read_bytes(), pp.golden_lock.read_bytes()
    src = write_jsonl(tmp_path / "ext.jsonl", [ext_item(i, system="Be brief." if i == 0 else None) for i in range(5)])

    rep = extend_golden(pp, None, src, "ext1", dry_run=True)
    assert rep["count"] == 5 and rep["dry_run"] and not pp.golden_ext("ext1").exists()
    assert pp.golden_ext_tags() == []

    rep = extend_golden(pp, None, src, "ext1", provenance="written blind by the user")
    assert pp.golden.read_bytes() == core_bytes and pp.golden_lock.read_bytes() == lock_bytes
    lock = read_json(pp.golden_ext_lock("ext1"))
    assert lock["tag"] == "ext1" and lock["count"] == 5 and lock["sha256"] == sha256_file(pp.golden_ext("ext1"))
    assert lock["ids"] == [f"ext-{i:03d}" for i in range(5)] and len(lock["dedupe_keys"]) == 5
    assert lock["parent_golden_sha256"] == read_json(pp.golden_lock)["sha256"]
    assert lock["provenance"] == "written blind by the user" and lock["frozen_at"]
    assert rep["by_source"] == {"real": 5} and rep["sha256"] == lock["sha256"]
    assert read_jsonl(pp.golden_ext("ext1"))[0]["meta"] == {"author": "blind"}
    assert pp.golden_ext_tags() == ["ext1"]

    every = load_golden(pp)
    assert len(every) == 12 + 5 and [g["golden_set"] for g in every] == ["core"] * 12 + ["ext1"] * 5
    assert [g["golden_set"] for g in load_golden(pp, "core")] == ["core"] * 12
    assert [g["id"] for g in load_golden(pp, "ext1")] == lock["ids"]
    with pytest.raises(FtmError) as e:
        load_golden(pp, "ext9")
    assert e.value.code == "BAD_GOLDEN_SET"
    assert golden_versions(pp) == {"core": read_json(pp.golden_lock)["sha256"], "ext1": lock["sha256"]}
    st = golden_status(pp)
    assert st["intact"] is True and st["extensions"] == [{"tag": "ext1", "count": 5, "intact": True}]

    for tag, code in (("ext1", "GOLDEN_EXT_EXISTS"), ("bad", "BAD_TAG"), ("ext", "BAD_TAG")):
        with pytest.raises(FtmError) as e:
            extend_golden(pp, None, src, tag)
        assert e.value.code == code
    # a second extension sorts numerically and stacks after the first
    extend_golden(pp, None, write_jsonl(tmp_path / "ext10.jsonl", [ext_item(i) for i in range(20, 22)]), "ext10")
    extend_golden(pp, None, write_jsonl(tmp_path / "ext2.jsonl", [ext_item(i) for i in range(30, 31)]), "ext2")
    assert pp.golden_ext_tags() == ["ext1", "ext2", "ext10"]
    assert [g["golden_set"] for g in load_golden(pp)][-3:] == ["ext2", "ext10", "ext10"]


def test_extend_golden_needs_an_intact_frozen_core(pp, tmp_path):
    from ftm.data import extend_golden
    src = write_jsonl(tmp_path / "ext.jsonl", [ext_item(0)])
    with pytest.raises(FtmError) as e:
        extend_golden(pp, None, src, "ext1")
    assert e.value.code == "NO_GOLDEN"
    frozen(pp, tmp_path)
    with open(pp.golden, "a", encoding="utf-8") as f:
        f.write("\n")
    with pytest.raises(FtmError) as e:
        extend_golden(pp, None, src, "ext1")
    assert e.value.code == "GOLDEN_TAMPERED" and not pp.golden_ext("ext1").exists()


def test_golden_extension_tamper_detection_per_file(pp, tmp_path):
    from ftm.data import extend_golden
    frozen(pp, tmp_path)
    extend_golden(pp, None, write_jsonl(tmp_path / "ext.jsonl", [ext_item(i) for i in range(3)]), "ext1")
    path = pp.golden_ext("ext1")
    good = path.read_bytes()
    path.write_bytes(good.replace(b"answer 0", b"answer X"))
    with pytest.raises(FtmError) as e:
        load_golden(pp)
    assert e.value.code == "GOLDEN_TAMPERED" and "golden_ext1.jsonl" in e.value.message
    assert len(load_golden(pp, "core")) == 12  # the core still verifies on its own
    st = golden_status(pp)
    assert st["intact"] is False and "golden_ext1.jsonl" in st["problem"]
    assert st["extensions"][0]["intact"] is False
    with pytest.raises(FtmError) as e:  # nothing is built on a tampered exam
        build_round_data(pp, text_spec(), 1)
    assert e.value.code == "GOLDEN_TAMPERED"
    path.unlink()
    with pytest.raises(FtmError) as e:
        load_golden(pp, "ext1")
    assert e.value.code == "GOLDEN_TAMPERED" and "missing" in e.value.message
    path.write_bytes(good)
    assert len(load_golden(pp)) == 15
    # the core is checked first and named in its own error
    with open(pp.golden, "a", encoding="utf-8") as f:
        f.write("\n")
    with pytest.raises(FtmError) as e:
        load_golden(pp, "ext1")
    assert e.value.code == "GOLDEN_TAMPERED" and "golden.jsonl" in e.value.message


def test_extend_golden_refuses_invalid_rows(pp, tmp_path):
    from ftm.data import extend_golden
    frozen(pp, tmp_path)
    bad = [
        {**ext_item(0), "source": "feedback"},
        {**ext_item(1), "id": None},
        {"id": "ext-x", "messages": [{"role": "user", "content": "a b c"}, {"role": "assistant", "content": "x"},
                                     {"role": "user", "content": "more"}, {"role": "assistant", "content": "y"}],
         "source": "real"},
        {"id": "ext-y", "input": "no messages", "output": "x", "source": "real"},
        "{broken",
    ]
    with pytest.raises(FtmError) as e:
        extend_golden(pp, None, write_jsonl(tmp_path / "bad.jsonl", [ext_item(9)] + bad), "ext1")
    assert e.value.code == "BAD_GOLDEN_EXT" and "5 invalid row(s)" in e.value.message
    assert "source must be real or synthetic" in e.value.message and "[system?, user, assistant]" in e.value.message
    # the answer must satisfy the spec (JSON task: schema-valid output)
    good = {"items": [{"task": "t", "owner": None, "due": None, "priority": "low"}]}
    with pytest.raises(FtmError) as e:
        extend_golden(pp, json_spec(), write_jsonl(tmp_path / "j.jsonl", [ext_item(0, answer="not json")]), "ext1")
    assert e.value.code == "BAD_GOLDEN_EXT" and "invalid_json_target" in e.value.message
    rep = extend_golden(pp, json_spec(), write_jsonl(tmp_path / "j2.jsonl", [ext_item(0, answer=json.dumps(good))]),
                        "ext1", dry_run=True)
    assert rep["count"] == 1
    assert not pp.golden_ext("ext1").exists()


def test_extend_golden_refuses_id_and_input_collisions(pp, tmp_path):
    from ftm.data import _load_data_rows, extend_golden
    frozen(pp, tmp_path)
    # a synthetic file of a REJECTED round still counts: its rows stay on disk
    rejected_text = f"rejected round input {words()}"
    add_data(pp, None, write_jsonl(tmp_path / "src" / "r2.jsonl", [{"input": rejected_text, "output": "o"}]),
             "synthetic", round=2)
    pp.round_dir(2).mkdir(parents=True, exist_ok=True)
    (pp.round_dir(2) / "decision.json").write_text(json.dumps({"round": 2, "accepted": False}), encoding="utf-8")
    pool, _ = _load_data_rows(pp)
    core = load_golden(pp, "core")
    train_only = next(r for r in pool if r["id"] not in {g["id"] for g in core})

    cases = {
        "id of a pool row": {**ext_item(0), "id": train_only["id"]},
        "id of a core item": {**ext_item(1), "id": core[0]["id"]},
        "input of a pool row": ext_item(2, text=train_only["messages"][0]["content"].upper()),
        "input of a rejected round's row": ext_item(3, text=rejected_text),
        "input of a core item": ext_item(4, text=core[1]["messages"][-2]["content"]),
    }
    for what, row in cases.items():
        with pytest.raises(FtmError) as e:
            extend_golden(pp, None, write_jsonl(tmp_path / "c.jsonl", [ext_item(50), row]), "ext1")
        assert e.value.code == "GOLDEN_EXT_CONFLICT", what
        assert not pp.golden_ext("ext1").exists() and not pp.golden_ext_lock("ext1").exists()
    dup = ext_item(60)
    with pytest.raises(FtmError) as e:  # within the file: same id, and same input under another id
        extend_golden(pp, None, write_jsonl(tmp_path / "d.jsonl", [dup, dup, {**dup, "id": "ext-other"}]), "ext1")
    assert e.value.code == "GOLDEN_EXT_CONFLICT" and "id already used" in e.value.message
    assert "same input as golden ext1:ext-060" in e.value.message
    # other extensions are exam items too
    first = ext_item(70)
    extend_golden(pp, None, write_jsonl(tmp_path / "e1.jsonl", [first]), "ext1")
    for row in (first, {**ext_item(71), "messages": first["messages"]}):
        with pytest.raises(FtmError) as e:
            extend_golden(pp, None, write_jsonl(tmp_path / "e2.jsonl", [row]), "ext2")
        assert e.value.code == "GOLDEN_EXT_CONFLICT" and "golden ext1" in e.value.message


def test_extend_golden_near_copies_refused_at_06_and_warned_from_04(pp, tmp_path):
    from ftm.data import extend_golden
    frozen(pp, tmp_path)
    base = [f"tok{i}" for i in range(30)]
    near = " ".join(base[:24] + [f"zz{i}" for i in range(6)])  # jaccard 0.625 with base
    loose = " ".join(base[:21] + [f"yy{i}" for i in range(9)])  # jaccard 0.486
    add_data(pp, None, write_jsonl(tmp_path / "src" / "pool.jsonl", [{"input": near, "output": "o"}]), "synthetic")
    with pytest.raises(FtmError) as e:
        extend_golden(pp, None, write_jsonl(tmp_path / "n.jsonl", [ext_item(0, text=" ".join(base))]), "ext1")
    assert e.value.code == "GOLDEN_EXT_CONFLICT" and "near-copy" in e.value.message and "0.625" in e.value.message

    pp2 = ProjectPaths(tmp_path / "projects" / "demo2")
    pp2.root.mkdir(parents=True)
    frozen(pp2, tmp_path / "b")
    add_data(pp2, None, write_jsonl(tmp_path / "src2" / "pool.jsonl", [{"input": loose, "output": "o"}]), "synthetic")
    rep = extend_golden(pp2, None, write_jsonl(tmp_path / "w.jsonl", [ext_item(0, text=" ".join(base))]), "ext1")
    assert rep["count"] == 1 and len(rep["near_pairs"]) == 1
    pair = rep["near_pairs"][0]
    assert pair["id"] == "ext-000" and pair["jaccard"] == pytest.approx(0.486, abs=1e-3)
    assert pair["other"] == "pool synthetic/pool.jsonl"
    assert any("ext-000 resembles" in w for w in rep["warnings"])


def test_golden_extension_files_never_become_training_data(pp, tmp_path):
    from ftm.data import _iter_data_files, _load_data_rows, extend_golden
    frozen(pp, tmp_path)
    items = [ext_item(i) for i in range(4)]
    extend_golden(pp, None, write_jsonl(tmp_path / "ext.jsonl", items), "ext1")
    assert all(p.parent.name in ("real", "synthetic", "feedback") for _, p in _iter_data_files(pp))
    rows, _ = _load_data_rows(pp)
    assert not {r["id"] for r in rows} & {i["id"] for i in items}
    # adding a copy of an extension item is refused as a golden duplicate
    rep = add_data(pp, None, write_jsonl(tmp_path / "leak.jsonl", [{"messages": items[0]["messages"]}]), "synthetic")
    assert rep["added"] == 0 and rep["duplicates"][0]["duplicate_of"] == "golden:ext1:ext-000"
    # a copy and a near-copy slipped into a data file are dropped at build
    text = items[1]["messages"][0]["content"]
    write_jsonl(pp.data / "synthetic" / "manual.jsonl", [
        {"id": "syn-copy", "messages": [{"role": "user", "content": text}, {"role": "assistant", "content": "a"}]},
        {"id": "syn-near", "messages": [{"role": "user", "content": text + " too"},
                                        {"role": "assistant", "content": "a"}]},
    ])
    m = build_round_data(pp, text_spec(), 1)
    ids = {r["id"] for r in read_jsonl(pp.round_dir(1) / "train.jsonl")}
    assert not ids & ({i["id"] for i in items} | {"syn-copy", "syn-near"})
    assert m["dropped_counts"]["golden_duplicate"] == 1 and m["dropped_counts"]["near_golden"] == 1
    assert next(d for d in m["dropped"] if d["reason"] == "near_golden")["golden_id"] == "ext-001"
    assert m["golden_count"] == 16 and m["golden_sha256"] == read_json(pp.golden_lock)["sha256"]
    assert set(m["golden_versions"]) == {"core", "ext1"}
    assert data_stats(pp)["golden"]["extensions"][0]["tag"] == "ext1"


def test_build_train_bytes_identical_after_a_far_extension(pp, tmp_path):
    from ftm.data import extend_golden
    frozen(pp, tmp_path)
    spec = text_spec()
    before = build_round_data(pp, spec, 1)
    train_before = (pp.round_dir(1) / "train.jsonl").read_bytes()
    manifest_before = read_json(pp.round_dir(1) / "data_manifest.json")
    assert before["golden_versions"] == {"core": read_json(pp.golden_lock)["sha256"]}
    extend_golden(pp, None, write_jsonl(tmp_path / "ext.jsonl", [ext_item(i) for i in range(5)]), "ext1")
    after = build_round_data(pp, spec, 1)
    assert (pp.round_dir(1) / "train.jsonl").read_bytes() == train_before
    manifest_after = read_json(pp.round_dir(1) / "data_manifest.json")
    changed = {k for k in manifest_before if manifest_before[k] != manifest_after[k]}
    assert changed - {"created"} == {"golden_count", "golden_versions"}  # created: same second or not
    assert after["golden_count"] == before["golden_count"] + 5 and after["sha256"] == before["sha256"]


def test_extend_golden_refuses_usage_corrections_and_trained_rows(pp, tmp_path):
    from ftm.data import extend_golden
    frozen(pp, tmp_path)
    corrected = f"usage prompt {words()}"
    append_jsonl(pp.usage, {"id": "u1", "prompt": corrected, "model": "m"})
    append_jsonl(pp.usage_ratings, {"output_id": "u1", "rating": 2, "correction": "fixed answer"})
    build_round_data(pp, text_spec(), 1)
    trained = read_jsonl(pp.round_dir(1) / "train.jsonl")
    assert any(r["messages"][-2]["content"] == corrected for r in trained)
    # a row that was trained on and later removed from data/ is still known to the model
    removed = next(r for r in trained if r["source"] == "synthetic")
    gen = pp.data / "synthetic" / "gen.jsonl"
    gen.write_text("".join(json.dumps(r) + "\n" for r in read_jsonl(gen) if r["id"] != removed["id"]),
                   encoding="utf-8")
    removed_text = removed["messages"][-2]["content"]
    for what, text in (("usage correction", corrected), ("trained r001/train.jsonl", removed_text)):
        with pytest.raises(FtmError) as e:
            extend_golden(pp, None, write_jsonl(tmp_path / "u.jsonl", [ext_item(0, text=text)]), "ext1")
        assert e.value.code == "GOLDEN_EXT_CONFLICT" and what in e.value.message, what
        with pytest.raises(FtmError) as e:  # near-copies too
            extend_golden(pp, None, write_jsonl(tmp_path / "u.jsonl", [ext_item(0, text=text + " please")]), "ext1")
        assert e.value.code == "GOLDEN_EXT_CONFLICT" and "near-copy" in e.value.message, what
    assert not pp.golden_ext("ext1").exists()


def test_golden_extension_without_lock_fails_closed(pp, tmp_path):
    from ftm.data import extend_golden, golden_versions
    frozen(pp, tmp_path)
    items = [ext_item(i) for i in range(3)]
    extend_golden(pp, None, write_jsonl(tmp_path / "ext.jsonl", items), "ext1")
    text = items[0]["messages"][0]["content"]
    # a correction of an eval output lands in data/feedback with the exam item's exact input
    write_jsonl(pp.data / "feedback" / "r001-ratings.jsonl", [
        {"id": "fb-leak", "source": "feedback",
         "messages": [{"role": "user", "content": text}, {"role": "assistant", "content": "a"}]}])
    pp.golden_ext_lock("ext1").unlink()
    st = golden_status(pp)
    assert st["intact"] is False and "golden_ext1.lock.json is missing" in st["problem"]
    assert st["extensions"] == [{"tag": "ext1", "count": 3, "intact": False, "problem": st["problem"]}]
    for gs in ("all", "ext1"):
        with pytest.raises(FtmError) as e:
            load_golden(pp, gs)
        assert e.value.code == "GOLDEN_TAMPERED" and "golden_ext1.jsonl" in e.value.message
    assert len(load_golden(pp, "core")) == 12
    with pytest.raises(FtmError) as e:  # no build on an exam with a missing lock
        build_round_data(pp, text_spec(), 1)
    assert e.value.code == "GOLDEN_TAMPERED" and not (pp.round_dir(1) / "train.jsonl").exists()
    with pytest.raises(FtmError) as e:
        extend_golden(pp, None, write_jsonl(tmp_path / "e2.jsonl", [ext_item(9)]), "ext2")
    assert e.value.code == "GOLDEN_TAMPERED"
    # the orphaned items still never count as trainable pool rows
    pool = data_stats(pp)["train_pool"]
    assert pool["dropped_counts"].get("golden_duplicate") == 1 and pool["by_source"]["feedback"] == 5
    assert golden_versions(pp) == {"core": read_json(pp.golden_lock)["sha256"]}
