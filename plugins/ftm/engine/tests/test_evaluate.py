import json
import sys
from typing import Any

import httpx
import pytest
import yaml

from ftm import defaults, evaluate
from ftm.evaluate import build_prompt, evaluate_items, generation_options, strip_think, summarize
from ftm.jobs import JobContext
from ftm.paths import Paths
from ftm.util import FtmError, read_json, read_jsonl, sha256_file, write_json, write_jsonl

SPEC = {
    "name": "notes2json",
    "task": "Turn meeting notes into JSON action items.",
    "system_prompt": "Extract action items. Reply with JSON only.",
    "output_format": "json",
    "json_schema": {"type": "object", "required": ["items"],
                    "properties": {"items": {"type": "array", "items": {"type": "object"}}}},
    "checks": [{"type": "json_valid"}, {"type": "json_schema"},
               {"type": "field_match", "path": "items[].owner", "min_ratio": 0.5}],
    "generation": {"temperature": 0.1, "max_tokens": 256, "num_ctx": 2048},
    "acceptance_criteria": [
        {"id": "AC-001", "description": "valid JSON", "verify": "check", "metric": "check:json_valid",
         "threshold": 0.95},
        {"id": "AC-002", "description": "owners right", "verify": "check", "metric": "check:field_match",
         "threshold": 0.8},
        {"id": "AC-003", "description": "all checks", "verify": "check", "metric": "check_pass_rate",
         "threshold": 0.9},
    ],
}


def rec(i: int, owner: str, source: str = "real", system: str | None = None) -> dict[str, Any]:
    msgs = [{"role": "user", "content": f"notes {i}: {owner} will send the deck"},
            {"role": "assistant", "content": json.dumps({"items": [{"task": "send deck", "owner": owner}]})}]
    if system:
        msgs.insert(0, {"role": "system", "content": system})
    return {"id": f"g-{i}", "messages": msgs, "source": source, "meta": {}}


class FakeClient:
    """Mimics ftm.ollama.OllamaClient.chat(model, messages, options, timeout) -> dict."""

    def __init__(self, script: list[Any]):
        self.script = list(script)
        self.calls: list[dict[str, Any]] = []

    def chat(self, model, messages, options=None, timeout=None):
        self.calls.append({"model": model, "messages": messages, "options": options, "timeout": timeout})
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, str):
            return {"content": item, "tokens_per_sec": 20.0, "eval_count": 40}
        return item


def ok(owner: str) -> str:
    return json.dumps({"items": [{"task": "send deck", "owner": owner}]})


# ---- pure helpers --------------------------------------------------------------------------
@pytest.mark.parametrize("raw, expected", [
    ("<think>\nhmm\n</think>\n\n{\"a\": 1}", '{"a": 1}'),
    ("<think>\n\n</think>\n\nhello", "hello"),
    ("reasoning leaked</think>answer", "answer"),
    ("answer<think>unfinished", "answer"),
    ("  plain  ", "plain"),
    (None, ""),
])
def test_strip_think(raw, expected):
    assert strip_think(raw) == expected


def test_build_prompt_injects_system_and_drops_reference():
    msgs, ref, user = build_prompt(rec(1, "Ana"), "SYS")
    assert msgs[0] == {"role": "system", "content": "SYS"}
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert ref == ok("Ana") and user.startswith("notes 1")


def test_build_prompt_keeps_existing_system_and_multiturn():
    r = rec(2, "Bo", system="OWN")
    r["messages"][1:1] = [{"role": "user", "content": "first"}, {"role": "assistant", "content": "ack"}]
    msgs, _, user = build_prompt(r, "SYS")
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    # multi-turn: input is the whole prior conversation (review ml#3), not just the last user turn
    assert msgs[0]["content"] == "OWN" and user == msgs and user[-1]["content"].startswith("notes 2")
    msgs, _, _ = build_prompt(rec(3, "Cy"), None)
    assert msgs[0]["role"] == "user"


def test_multiturn_input_is_rendered_with_context_for_judges_and_raters():
    from ftm.judging import render_input
    r = rec(4, "Di")
    r["messages"][0:0] = [{"role": "user", "content": "Draft a reply to Bob"},
                          {"role": "assistant", "content": "Hi Bob, thanks..."}]
    msgs, _, inp = build_prompt(r, "SYS")
    assert msgs[0] == {"role": "system", "content": "SYS"}  # the spec prompt is sent, not stored in input
    assert [m["role"] for m in inp] == ["user", "assistant", "user"]
    text = render_input(inp)
    assert text.startswith("user: Draft a reply to Bob") and "assistant: Hi Bob" in text and "notes 4" in text
    rows = evaluate_items(SPEC, [r], "m", FakeClient([ok("Di")]))
    assert rows[0]["input"] == inp


def test_build_prompt_strips_think_in_reference():
    r = rec(1, "Ana")
    r["messages"][-1]["content"] = defaults.THINK_PREFIX + "hi"
    assert build_prompt(r, None)[1] == "hi"


@pytest.mark.parametrize("messages", [[], [{"role": "user", "content": "x"}],
                                      [{"role": "system", "content": "s"}, {"role": "assistant", "content": "a"}]])
def test_build_prompt_rejects_bad_golden(messages):
    with pytest.raises(FtmError) as e:
        build_prompt({"id": "bad", "messages": messages}, None)
    assert e.value.code == "BAD_GOLDEN"


def test_generation_options_from_spec_and_defaults():
    assert generation_options(SPEC) == {"temperature": 0.1, "num_predict": 256, "num_ctx": 2048,
                                        "seed": defaults.SEED, "top_p": 0.8, "top_k": 20}
    opts = generation_options({"generation": {"top_k": 5, "temperature": None}})
    assert opts["top_k"] == 5
    assert opts["temperature"] == defaults.DEFAULT_GENERATION["temperature"]
    assert opts["num_predict"] == defaults.DEFAULT_GENERATION["max_tokens"]


# ---- evaluate_items ---------------------------------------------------------------------------
def test_evaluate_items_grades_and_reports_progress():
    items = [rec(1, "Ana"), rec(2, "Bo", source="synthetic")]
    client = FakeClient(["<think>\n\n</think>\n\n" + ok("ana"), "Sure! " + ok("Cy")])
    seen = []
    rows = evaluate_items(SPEC, items, "ftm-x:r001", client, progress=lambda s, t, m: seen.append((s, t)))
    assert client.calls[0]["model"] == "ftm-x:r001"
    assert client.calls[0]["messages"][0]["role"] == "system"
    assert client.calls[0]["options"]["num_predict"] == 256
    assert client.calls[0]["timeout"] == defaults.EVAL_ITEM_TIMEOUT_S
    assert rows[0]["output"] == ok("ana") and rows[0]["check_pass"] is True
    assert rows[0]["checks"] == {"json_valid": True, "json_schema": True,
                                 "field_match": True, "no_extra_text": True}
    assert rows[1]["check_pass"] is False and rows[1]["source"] == "synthetic"
    assert set(rows[1]["check_details"]) == {"json_valid", "json_schema", "field_match",
                                             "no_extra_text"}
    assert rows[0]["tokens_per_sec"] == 20.0 and rows[0]["eval_count"] == 40
    assert set(rows[0]) >= {"id", "source", "input", "reference", "output", "checks", "check_pass",
                            "check_score", "latency_s", "tokens_per_sec"}
    assert (2, 2) in seen and (0, 2) in seen


def test_timeout_is_retried_once_then_succeeds():
    client = FakeClient([httpx.ReadTimeout("slow"), ok("Ana")])
    rows = evaluate_items(SPEC, [rec(1, "Ana")], "m", client)
    assert len(client.calls) == 2 and rows[0]["check_pass"] and "error" not in rows[0]


def test_timeout_twice_records_failed_item_and_continues():
    client = FakeClient([FtmError("OLLAMA_TIMEOUT", "t"), TimeoutError("t"), ok("Bo")])
    rows = evaluate_items(SPEC, [rec(1, "Ana"), rec(2, "Bo")], "m", client)
    assert len(client.calls) == 3
    assert rows[0]["output"] == "" and rows[0]["check_pass"] is False and "timeout" in rows[0]["error"]
    assert rows[1]["check_pass"] is True


def test_all_items_timing_out_aborts():
    client = FakeClient([TimeoutError()] * 4)
    with pytest.raises(FtmError) as e:
        evaluate_items(SPEC, [rec(1, "Ana"), rec(2, "Bo")], "m", client)
    assert e.value.code == "EVAL_TIMEOUT" and e.value.retryable


@pytest.mark.parametrize("exc", [httpx.ConnectError("refused"), ConnectionRefusedError(),
                                 FtmError("OLLAMA_DOWN", "down")])
def test_ollama_unreachable_aborts_with_hint(exc):
    client = FakeClient([ok("Ana"), exc])
    with pytest.raises(FtmError) as e:
        evaluate_items(SPEC, [rec(1, "Ana"), rec(2, "Bo")], "m", client)
    assert e.value.code == "OLLAMA_DOWN" and "Start Ollama" in e.value.hint and e.value.retryable
    assert len(client.calls) == 2  # no retry when the server is down


def test_other_client_errors_propagate():
    client = FakeClient([FtmError("OLLAMA_MODEL_MISSING", "no such model")])
    with pytest.raises(FtmError) as e:
        evaluate_items(SPEC, [rec(1, "Ana")], "m", client)
    assert e.value.code == "OLLAMA_MODEL_MISSING"


def test_bad_checks_fail_before_any_generation():
    client = FakeClient([])
    with pytest.raises(FtmError) as e:
        evaluate_items({**SPEC, "checks": [{"type": "bogus"}]}, [rec(1, "Ana")], "m", client)
    assert e.value.code == "BAD_CHECK" and client.calls == []


# ---- summarize ------------------------------------------------------------------------------
def test_summarize():
    rows = [
        {"source": "real", "check_pass": True, "check_score": 1.0, "checks": {"a": True, "b": True},
         "latency_s": 1.0, "tokens_per_sec": 20.0, "eval_count": 100},
        {"source": "real", "check_pass": False, "check_score": 0.5, "checks": {"a": True, "b": False},
         "latency_s": 3.0, "tokens_per_sec": 10.0, "eval_count": 100},
        {"source": "synthetic", "check_pass": False, "check_score": 0.0, "checks": {"a": False, "b": False},
         "latency_s": 2.0, "tokens_per_sec": None, "eval_count": 0, "error": "timeout"},
    ]
    s = summarize(rows, ["a", "b"])
    assert s["n"] == 3 and s["check_pass_rate"] == pytest.approx(0.3333)
    assert s["mean_check_score"] == 0.5
    assert s["by_check"] == {"a": pytest.approx(0.6667), "b": pytest.approx(0.3333)}
    assert s["tokens_per_sec"] == pytest.approx(13.33)  # 200 tokens in 15 s
    assert s["by_source"]["real"] == {"n": 2, "check_pass_rate": 0.5, "mean_check_score": 0.75}
    assert s["errors"] == 1 and s["mean_latency_s"] == 2.0
    empty = summarize([], [])
    assert empty["n"] == 0 and empty["tokens_per_sec"] is None and empty["check_pass_rate"] == 0.0
    assert s["eval_samples"] == 1 and empty["eval_samples"] == 1


def test_eval_samples():
    assert evaluate.eval_samples(SPEC) == defaults.EVAL_SAMPLES
    assert evaluate.eval_samples(SPEC, 5) == 5
    assert evaluate.eval_samples(SPEC, 0) == 1 and evaluate.eval_samples(SPEC, 999) == defaults.EVAL_SAMPLES_MAX
    greedy = {**SPEC, "generation": {**SPEC["generation"], "temperature": 0}}
    assert evaluate.eval_samples(greedy, 5) == 1  # identical answers: sampling again measures nothing


def test_evaluate_items_samples_keep_first_answer_and_average_checks():
    """The row's output/checks stay the seed-SEED answer (judges see it); rates use every answer."""
    items = [rec(1, "Ana")]
    client = FakeClient([ok("Ana"), ok("Zed"), "garbage"])  # pass, owner wrong, invalid JSON
    rows = evaluate_items(SPEC, items, "m", client, samples=3)
    r = rows[0]
    assert [c["options"]["seed"] for c in client.calls] == [defaults.SEED, defaults.SEED + 1, defaults.SEED + 2]
    assert r["output"] == ok("Ana") and r["check_pass"] is True and r["n_samples"] == 3
    assert [s["seed"] for s in r["samples"]] == [defaults.SEED + 1, defaults.SEED + 2]
    assert r["samples"][1]["output"] == "garbage" and r["samples"][1]["check_pass"] is False
    assert r["check_pass_frac"] == pytest.approx(0.3333)
    assert r["checks_frac"]["json_valid"] == pytest.approx(0.6667)
    assert r["checks_frac"]["field_match"] == pytest.approx(0.3333)
    s = summarize(rows, ["json_valid", "json_schema", "field_match"])
    assert s["eval_samples"] == 3 and s["check_pass_rate"] == pytest.approx(0.3333)
    assert s["by_check"]["json_valid"] == pytest.approx(0.6667)
    assert s["by_source"]["real"]["check_pass_rate"] == pytest.approx(0.3333)


def test_evaluate_items_sample_timeout_counts_as_fail():
    """A timed-out extra answer is the empty output it is: a fail in the fraction, with its error kept."""
    client = FakeClient([ok("Ana"), httpx.ReadTimeout("slow"), httpx.ReadTimeout("slow"), ok("Ana")]
                        + [ok("Ana")] * 9)  # 3 more items, all answered: 1 of 8 extra answers timed out
    rows = evaluate_items(SPEC, [rec(1, "Ana")] * 4, "m", client, samples=3, retries=1)
    r = rows[0]
    assert "error" not in r and r["samples"][0]["error"].startswith("timeout")
    assert r["check_pass_frac"] == pytest.approx(0.6667) and r["n_samples"] == 3
    assert "check_details" in r["samples"][1]
    assert summarize(rows, ["json_valid"])["sample_errors"] == 1


def test_evaluate_items_fails_when_many_extra_answers_time_out():
    """Timed-out answers grade as fails; past EVAL_SAMPLE_TIMEOUT_MAX_SHARE the rates would measure the GPU."""
    slow = [httpx.ReadTimeout("slow")] * 2
    client = FakeClient([ok("Ana")] + slow + slow + [ok("Bo")] + [ok("Bo")] * 2)
    with pytest.raises(FtmError) as e:
        evaluate_items(SPEC, [rec(1, "Ana"), rec(2, "Bo")], "m", client, samples=3, retries=1)
    assert e.value.code == "EVAL_TIMEOUT" and e.value.retryable and "2 of 4 extra" in e.value.message


# ---- run (I/O) --------------------------------------------------------------------------------
@pytest.fixture
def project(tmp_path):
    """A project dir read through the real ftm.spec.load_spec and ftm.data.load_golden."""
    paths = Paths(tmp_path / "home")
    pp = paths.project("notes2json")
    pp.root.mkdir(parents=True)
    pp.spec.write_text(yaml.safe_dump(SPEC, sort_keys=False), encoding="utf-8")
    freeze(pp, [rec(1, "Ana"), rec(2, "Bo", source="synthetic"), rec(3, "Cy")])
    return paths, pp


def freeze(pp, rows):
    write_jsonl(pp.golden, rows)
    write_json(pp.golden_lock, {"sha256": sha256_file(pp.golden), "count": len(rows)})


def test_run_writes_outputs_and_summary(project):
    paths, pp = project
    write_json(pp.round_dir(1) / "export.json", {"ollama_model": "ftm-notes2json:r001", "chosen_quant": "Q8_0"})
    client = FakeClient([ok("Ana"), ok("Bo"), "garbage"])
    ctx = JobContext(None)
    result = evaluate.run(ctx, paths, pp, 1, {"samples": 1}, client=client)
    out = read_jsonl(pp.round_dir(1) / "eval" / "outputs.jsonl")
    summary = read_json(pp.round_dir(1) / "eval" / "summary.json")
    assert [r["id"] for r in out] == ["g-1", "g-2", "g-3"]
    assert summary["n"] == 3 and summary["check_pass_rate"] == pytest.approx(0.6667)
    assert summary["model"] == "ftm-notes2json:r001" and summary["round"] == 1
    assert summary["by_check"]["no_extra_text"] == pytest.approx(0.6667)
    assert summary["tokens_per_sec"] == 20.0
    assert result["check_pass_rate"] == summary["check_pass_rate"]
    assert len(result["artifacts"]) == 2
    assert ctx.job["progress"] == {"step": 3, "total": 3, "message": "graded 3/3 (g-3): fail"}


def test_run_limit_and_timeout_args(project):
    paths, pp = project
    write_json(pp.round_dir(2) / "export.json", {"ollama_model": "m"})
    client = FakeClient([ok("Ana")])
    result = evaluate.run(None, paths, pp, 2, {"limit": 1, "timeout": 7, "samples": 1}, client=client)
    assert result["n"] == 1 and client.calls[0]["timeout"] == 7.0


def test_run_samples_each_item_by_default(project):
    """Without `samples` a sampling spec gets EVAL_SAMPLES answers per item, seeds SEED, SEED+1, ..."""
    paths, pp = project
    write_json(pp.round_dir(1) / "export.json", {"ollama_model": "m"})
    k = defaults.EVAL_SAMPLES
    client = FakeClient([ok("Ana")] * k + [ok("Bo")] * k + ["garbage"] * k)
    evaluate.run(None, paths, pp, 1, {}, client=client)
    summary = read_json(pp.round_dir(1) / "eval" / "summary.json")
    assert summary["eval_samples"] == k and len(client.calls) == 3 * k
    assert [c["options"]["seed"] for c in client.calls[:k]] == [defaults.SEED + j for j in range(k)]


def test_run_requires_export(project):
    paths, pp = project
    with pytest.raises(FtmError) as e:
        evaluate.run(None, paths, pp, 1, {}, client=FakeClient([]))
    assert e.value.code == "NOT_EXPORTED" and "ftm export --reexport --round 1" in e.value.hint
    assert e.value.next_actions == ["ftm export --reexport --round 1"]
    write_json(pp.round_dir(1) / "export.json", {"chosen_quant": "Q8_0"})
    with pytest.raises(FtmError):
        evaluate.run(None, paths, pp, 1, {}, client=FakeClient([]))


def test_run_empty_or_unfrozen_golden(project):
    paths, pp = project
    write_json(pp.round_dir(1) / "export.json", {"ollama_model": "m"})
    freeze(pp, [])
    with pytest.raises(FtmError) as e:
        evaluate.run(None, paths, pp, 1, {}, client=FakeClient([]))
    assert e.value.code == "NO_GOLDEN"
    pp.golden_lock.unlink()
    with pytest.raises(FtmError) as e:
        evaluate.run(None, paths, pp, 1, {}, client=FakeClient([]))
    assert e.value.code == "NO_GOLDEN"


def test_run_bad_spec_propagates(project):
    paths, pp = project
    write_json(pp.round_dir(1) / "export.json", {"ollama_model": "m"})
    pp.spec.write_text("name: notes2json\n", encoding="utf-8")
    with pytest.raises(FtmError) as e:
        evaluate.run(None, paths, pp, 1, {}, client=FakeClient([]))
    assert e.value.code == "BAD_SPEC"


def test_run_ollama_down_writes_nothing(project):
    paths, pp = project
    write_json(pp.round_dir(1) / "export.json", {"ollama_model": "m"})
    with pytest.raises(FtmError) as e:
        evaluate.run(None, paths, pp, 1, {}, client=FakeClient([httpx.ConnectError("refused")]))
    assert e.value.code == "OLLAMA_DOWN"
    assert not (pp.round_dir(1) / "eval" / "summary.json").exists()


def test_light_env_does_not_import_torch():
    assert "torch" not in sys.modules and "transformers" not in sys.modules


# ---- golden extensions ------------------------------------------------------------------------
def _extend(pp, tmp_path, rows, tag="ext1"):
    from ftm.data import extend_golden
    from ftm.spec import load_spec
    src = tmp_path / f"{tag}.jsonl"
    write_jsonl(src, rows)
    return extend_golden(pp, load_spec(pp.spec), src, tag)


def test_run_reports_each_golden_set(project, tmp_path):
    paths, pp = project
    lock_sha = read_json(pp.golden_lock)["sha256"]
    rep = _extend(pp, tmp_path, [{**rec(i, o), "id": f"x-{i}"} for i, o in ((4, "Dee"), (5, "Eve"))])
    write_json(pp.round_dir(1) / "export.json", {"ollama_model": "m"})
    client = FakeClient([ok("Ana"), ok("Bo"), "garbage", ok("Dee"), "garbage"])
    evaluate.run(None, paths, pp, 1, {"samples": 1}, client=client)
    out = read_jsonl(pp.round_dir(1) / "eval" / "outputs.jsonl")
    assert [(r["id"], r["golden_set"]) for r in out] == [("g-1", "core"), ("g-2", "core"), ("g-3", "core"),
                                                         ("x-4", "ext1"), ("x-5", "ext1")]
    s = read_json(pp.round_dir(1) / "eval" / "summary.json")
    assert s["n"] == 5 and s["check_pass_rate"] == pytest.approx(0.6)  # headline over every item
    assert s["golden_versions"] == {"core": lock_sha, "ext1": rep["sha256"]}
    core, ext = s["by_golden_set"]["core"], s["by_golden_set"]["ext1"]
    assert core["n"] == 3 and core["check_pass_rate"] == pytest.approx(0.6667)
    assert ext["n"] == 2 and ext["check_pass_rate"] == 0.5 and ext["by_check"]["json_valid"] == 0.5
    assert set(core) == {"n", "check_pass_rate", "mean_check_score", "by_check", "by_source"}
    assert set(ext["by_source"]) == {"real"}


def test_run_core_only_has_versions_but_no_per_set_block(project):
    paths, pp = project
    write_json(pp.round_dir(1) / "export.json", {"ollama_model": "m"})
    evaluate.run(None, paths, pp, 1, {"samples": 1}, client=FakeClient([ok("Ana"), ok("Bo"), ok("Cy")]))
    s = read_json(pp.round_dir(1) / "eval" / "summary.json")
    assert s["golden_versions"] == {"core": read_json(pp.golden_lock)["sha256"]} and "by_golden_set" not in s
    assert "previous_eval" not in s


def test_champion_reeval_moves_the_old_eval_aside(project, tmp_path):
    paths, pp = project
    write_json(pp.round_dir(0) / "export.json", {"ollama_model": "ftm-notes2json:r000"})
    evaluate.run(None, paths, pp, 0, {"samples": 1}, client=FakeClient([ok("Ana"), ok("Bo"), ok("Cy")]))
    old_summary = (pp.round_dir(0) / "eval" / "summary.json").read_bytes()
    core_sha = read_json(pp.golden_lock)["sha256"]
    _extend(pp, tmp_path, [{**rec(4, "Dee"), "id": "x-4"}])
    # a failing re-eval leaves the old results where they are
    with pytest.raises(FtmError):
        evaluate.run(None, paths, pp, 0, {"samples": 1, "champion_reeval": True},
                     client=FakeClient([httpx.ConnectError("refused")]))
    assert (pp.round_dir(0) / "eval" / "summary.json").read_bytes() == old_summary
    result = evaluate.run(None, paths, pp, 0, {"samples": 1, "champion_reeval": True},
                          client=FakeClient([ok("Ana"), ok("Bo"), ok("Cy"), ok("Dee")]))
    prev = sorted(p for p in pp.round_dir(0).iterdir() if p.name.startswith("eval.prev-"))
    assert len(prev) == 1 and prev[0].name.startswith(f"eval.prev-{core_sha[:8]}-")
    assert (prev[0] / "summary.json").read_bytes() == old_summary and (prev[0] / "outputs.jsonl").exists()
    s = read_json(pp.round_dir(0) / "eval" / "summary.json")
    assert s["n"] == 4 and set(s["golden_versions"]) == {"core", "ext1"} and result["previous_eval"] == str(prev[0])
    # a second re-eval keeps both earlier evals (named after the exam each was made on)
    evaluate.run(None, paths, pp, 0, {"samples": 1, "champion_reeval": True},
                 client=FakeClient([ok("Ana"), ok("Bo"), ok("Cy"), ok("Dee")]))
    assert len([p for p in pp.round_dir(0).iterdir() if p.name.startswith("eval.prev-")]) == 2


def test_champion_reeval_keeps_new_results_when_the_old_eval_is_locked(project, tmp_path, monkeypatch):
    from pathlib import Path
    paths, pp = project
    write_json(pp.round_dir(0) / "export.json", {"ollama_model": "ftm-notes2json:r000"})
    evaluate.run(None, paths, pp, 0, {"samples": 1}, client=FakeClient([ok("Ana"), ok("Bo"), ok("Cy")]))
    old_summary = (pp.round_dir(0) / "eval" / "summary.json").read_bytes()
    _extend(pp, tmp_path, [{**rec(4, "Dee"), "id": "x-4"}])
    real_rename = Path.rename

    def locked(self, target):
        if self.name == "eval":  # a viewer holds a file under rounds/r000/eval (WinError 32)
            raise PermissionError(32, "The process cannot access the file")
        return real_rename(self, target)
    monkeypatch.setattr(Path, "rename", locked)
    with pytest.raises(FtmError) as e:
        evaluate.run(None, paths, pp, 0, {"samples": 1, "champion_reeval": True},
                     client=FakeClient([ok("Ana"), ok("Bo"), ok("Cy"), ok("Dee")]))
    assert e.value.code == "EVAL_BACKUP_FAILED" and e.value.retryable and "eval.new-" in e.value.hint
    assert (pp.round_dir(0) / "eval" / "summary.json").read_bytes() == old_summary
    new = [p for p in pp.round_dir(0).iterdir() if p.name.startswith("eval.new-")]
    assert len(new) == 1 and read_json(new[0] / "summary.json")["n"] == 4 and (new[0] / "outputs.jsonl").exists()
    assert not any(p.name.startswith("eval.prev-") for p in pp.round_dir(0).iterdir())
    monkeypatch.setattr(Path, "rename", real_rename)
    evaluate.run(None, paths, pp, 0, {"samples": 1, "champion_reeval": True},
                 client=FakeClient([ok("Ana"), ok("Bo"), ok("Cy"), ok("Dee")]))
    assert read_json(pp.round_dir(0) / "eval" / "summary.json")["n"] == 4
    assert [p.name.startswith("eval.prev-") for p in pp.round_dir(0).iterdir()].count(True) == 1
