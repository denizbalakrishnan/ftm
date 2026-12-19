from __future__ import annotations

import pytest
from g_round_fixtures import (
    FakeOllama,
    golden_input,
    judgment,
    make_project,
    out_row,
    spec,
    write_judgments,
    write_outputs,
)

from ftm import decide as D
from ftm import defaults
from ftm.project import Project, registry_load
from ftm.util import FtmError, append_jsonl, read_json, read_jsonl, sha256_file, write_json, write_jsonl


@pytest.fixture(autouse=True)
def plenty_of_disk(monkeypatch):
    monkeypatch.setattr(D, "free_gb", lambda path: 100.0)


def _pool(pp, n=120):
    write_jsonl(pp.source_dir("real") / "notes.jsonl",
                [{"id": f"r{i}", "messages": [{"role": "user", "content": f"x {i}"},
                                              {"role": "assistant", "content": "ok"}], "source": "real"}
                 for i in range(n)])


def _round(pp, r, *, cand_wins=True, n=10, tps=30.0, plan=True, telemetry=None):
    """A judged + rated round r (r > 0 is pairwise against the previous champion)."""
    rows = [out_row(i, output=f"ok r{r} {i}", passed=(True, i != 0)) for i in range(n)]
    write_outputs(pp, r, rows, tps=tps)
    pref = "candidate" if cand_wins else "champion"
    js = [judgment(i, 4 if cand_wins else 2, 4, None if r == 0 else (3, 3), None if r == 0 else pref,
                   evidence="minor wording issue") for i in range(n)]
    write_judgments(pp, r, js)
    write_jsonl(pp.round_dir(r) / "ratings.jsonl", [])
    if plan and r > 0:
        write_json(pp.round_dir(r) / "plan.json", {"round": r, "hypothesis": f"hypothesis {r}", "changes": {}})
    write_json(pp.round_dir(r) / "export.json", {"chosen_quant": "Q4_K_M", "candidates": [], "ollama_model": f"r{r}"})
    if telemetry is not None:
        write_json(pp.round_dir(r) / "telemetry.json", telemetry)


def _decide(paths, pp, r, client, s=None):
    project = Project.load(pp)
    project.round = r
    project.state = "rated"
    rep = D.decide(paths, pp, project, s or spec(), r, ollama_client=client)
    return rep, Project.load(pp)


# ---- whole flow ----------------------------------------------------------------------------

def test_round0_is_accepted_and_promoted(tmp_path):
    paths, pp, _ = make_project(tmp_path, state="rated", n_golden=10)
    _pool(pp)
    _round(pp, 0)
    client = FakeOllama({"ftm-demo:r000"})
    rep, project = _decide(paths, pp, 0, client)
    assert rep["accepted"] and rep["champion_after"] == 0 and rep["state"] == "decided"
    assert client.copies == [("ftm-demo:r000", "ftm-demo:latest")]
    assert project.champion_round == 0 and project.consecutive_rejections == 0 and project.state == "decided"
    reg = registry_load(paths)["projects"]["demo"]
    assert reg["champion"] == "ftm-demo:r000" and reg["latest"] == "ftm-demo:latest" and reg["round"] == 0
    assert reg["task"] == spec()["task"] and "score" in reg["metrics"]
    rd = pp.round_dir(0)
    for f in ("metrics.json", "decision.json", "feedback.md"):
        assert (rd / f).exists()
    dec = read_json(rd / "decision.json")
    assert {"accepted", "reasons", "champion_before", "champion_after"} <= set(dec)
    led = read_jsonl(pp.ledger)
    assert len(led) == 1 and led[0]["round"] == 0 and led[0]["accepted"] is True
    assert led[0]["hypothesis"].startswith("baseline") and "score" in led[0]["metrics"]
    assert rep["suggestion"]["change"] == "first_finetune"


def test_accept_then_prune_keeps_previous_champion(tmp_path):
    paths, pp, _ = make_project(tmp_path, state="rated")
    _pool(pp)
    client = FakeOllama({f"ftm-demo:r{r:03d}" for r in range(4)})
    _round(pp, 0)
    _decide(paths, pp, 0, client)
    _round(pp, 1, cand_wins=True)
    (pp.round_dir(0) / "model-q4.gguf").write_bytes(b"x")
    rep, project = _decide(paths, pp, 1, client)
    assert rep["accepted"] and project.champion_round == 1
    assert rep["pruned"] == []  # round 0 is the previous champion: kept
    assert (pp.round_dir(0) / "model-q4.gguf").exists()
    _round(pp, 2, cand_wins=True)
    rep, project = _decide(paths, pp, 2, client)
    assert rep["pruned"] == ["ftm-demo:r000"]
    assert not (pp.round_dir(0) / "model-q4.gguf").exists()
    assert "ftm-demo:r001" in client.models and "ftm-demo:r002" in client.models
    assert client.copies[-1] == ("ftm-demo:r002", "ftm-demo:latest")
    assert registry_load(paths)["projects"]["demo"]["round"] == 2


def _sampled(rows, fracs):
    """Give outputs rows 3 eval answers each with the given check-pass fractions."""
    for r, f in zip(rows, fracs):
        r.update({"n_samples": 3, "check_pass_frac": f, "samples": [{}, {}]})
    return rows


def test_decide_check_gate_widens_only_for_sampling_noise(tmp_path):
    """Champion passes 19/20 on its one answer; the candidate (3 answers per item) passes 3 flaky items 2 of
    3 times: 0.95 -> 0.90 is beyond the flat 0.02, but within the seed noise those answers show."""
    paths, pp, _ = make_project(tmp_path, state="rated", n_golden=20)
    _pool(pp)
    client = FakeOllama({"ftm-demo:r000", "ftm-demo:r001"})
    _round(pp, 0, n=20)
    _decide(paths, pp, 0, client)
    _round(pp, 1, n=20, cand_wins=True)
    rows = [out_row(i, output=f"ok r1 {i}", passed=(True, i != 0)) for i in range(20)]
    write_outputs(pp, 1, _sampled(rows, [0.6667 if i in (1, 2, 3) else (0.3333 if i == 0 else 1.0) for i in range(20)]))
    summary = read_json(pp.round_dir(1) / "eval" / "summary.json")
    write_json(pp.round_dir(1) / "eval" / "summary.json", {**summary, "eval_samples": 3})
    rep, project = _decide(paths, pp, 1, client)
    m = read_json(pp.round_dir(1) / "metrics.json")
    assert m["check_pass_rate"] == pytest.approx(0.9167, abs=1e-3) and m["eval_samples"] == 3
    noise = m["check_noise"]
    assert noise["answers"] == {"candidate": 3, "champion": 1} and noise["margin"] > 0.95 - 0.9167
    line = next(r for r in rep["reasons"] if "check_pass_rate" in r)
    assert line.startswith("PASS") and "sampling-noise standard error, 3 vs 1 answers per item" in line
    assert rep["accepted"] and project.champion_round == 1


def test_decide_check_gate_stays_flat_without_sampling(tmp_path):
    """One answer per item on both sides (greedy decoding, old rounds): no noise estimate, flat 0.02, so a
    deterministic two-item regression fails however the judges vote."""
    paths, pp, _ = make_project(tmp_path, state="rated", n_golden=20)
    _pool(pp)
    client = FakeOllama({"ftm-demo:r000", "ftm-demo:r001"})
    _round(pp, 0, n=20)
    _decide(paths, pp, 0, client)
    _round(pp, 1, n=20, cand_wins=True)
    write_outputs(pp, 1, [out_row(i, output=f"ok r1 {i}", passed=(True, i not in (0, 1, 2))) for i in range(20)])
    rep, _ = _decide(paths, pp, 1, client)
    assert "check_noise" not in read_json(pp.round_dir(1) / "metrics.json")
    assert not rep["accepted"] and any(r.startswith("FAIL check_pass_rate") and "- 0.02)" in r for r in rep["reasons"])


def test_decide_warns_about_timed_out_extra_answers(tmp_path):
    paths, pp, _ = make_project(tmp_path, state="rated")
    _pool(pp)
    client = FakeOllama({"ftm-demo:r000"})
    _round(pp, 0)
    summary = read_json(pp.round_dir(0) / "eval" / "summary.json")
    write_json(pp.round_dir(0) / "eval" / "summary.json", {**summary, "sample_errors": 2})
    rep, _ = _decide(paths, pp, 0, client)
    assert any("2 extra eval answer(s) timed out" in w for w in rep["warnings"])


def test_feedback_failing_checks_note_the_rate_over_all_answers(tmp_path):
    paths, pp, _ = make_project(tmp_path, state="rated", n_golden=10)
    _pool(pp)
    client = FakeOllama({"ftm-demo:r000"})
    _round(pp, 0)
    rows = [out_row(i, output=f"ok r0 {i}", passed=(True, i != 0)) for i in range(10)]
    for i, r in enumerate(rows):  # starts_ok fails g000's first answer; max_chars fails only extra answers
        r["checks_frac"] = {"starts_ok": 0.3333 if i == 0 else 1.0, "max_chars": 0.3333 if i in (1, 2, 3) else 1.0}
    write_outputs(pp, 0, _sampled(rows, [0.3333] * 4 + [1.0] * 6))
    summary = read_json(pp.round_dir(0) / "eval" / "summary.json")
    write_json(pp.round_dir(0) / "eval" / "summary.json", {**summary, "eval_samples": 3})
    _decide(paths, pp, 0, client)
    fb = (pp.round_dir(0) / "feedback.md").read_text(encoding="utf-8")
    assert "**starts_ok**: 1/10 items fail" in fb and "the pass rate is 93% for `starts_ok`" in fb
    assert "**max_chars**: passes on every item's first answer but fails on some extra sampled answers" in fb
    assert "the pass rate is 80% for `max_chars`" in fb


def test_feedback_reports_extra_answer_failures_without_first_answer_failures(tmp_path):
    paths, pp, _ = make_project(tmp_path, state="rated", n_golden=10)
    _pool(pp)
    client = FakeOllama({"ftm-demo:r000"})
    _round(pp, 0)
    rows = [out_row(i, output=f"ok r0 {i}") for i in range(10)]
    for i, r in enumerate(rows):
        r["checks_frac"] = {"starts_ok": 1.0, "max_chars": 0.6667 if i < 3 else 1.0}
    write_outputs(pp, 0, _sampled(rows, [0.6667] * 3 + [1.0] * 7))
    summary = read_json(pp.round_dir(0) / "eval" / "summary.json")
    write_json(pp.round_dir(0) / "eval" / "summary.json", {**summary, "eval_samples": 3})
    _decide(paths, pp, 0, client)
    fb = (pp.round_dir(0) / "feedback.md").read_text(encoding="utf-8")
    assert "No check fails on the first answer of any item." in fb and "No check failures." not in fb
    assert "the pass rate is 90% for `max_chars`" in fb


def test_reject_counts_prunes_candidate_and_pauses_on_plateau(tmp_path):
    paths, pp, _ = make_project(tmp_path, state="rated")
    _pool(pp)
    client = FakeOllama({f"ftm-demo:r{r:03d}" for r in range(5)})
    _round(pp, 0)
    _decide(paths, pp, 0, client)
    for r in (1, 2, 3):
        _round(pp, r, cand_wins=False)
        rep, project = _decide(paths, pp, r, client)
        assert not rep["accepted"] and project.champion_round == 0
        assert project.consecutive_rejections == r
        assert f"ftm-demo:r{r:03d}" in client.deleted
        assert any(x.startswith("FAIL win_rate") for x in rep["reasons"])
    assert project.state == "paused" and "plateau" in project.pause_reason
    assert rep["state"] == "paused"
    assert "ftm-demo:r000" in client.models  # champion never pruned
    assert len(client.copies) == 1
    dec = read_json(pp.round_dir(3) / "decision.json")
    assert dec["paused"] and dec["champion_before"] == 0 and dec["champion_after"] == 0


def test_accept_resets_rejections(tmp_path):
    paths, pp, _ = make_project(tmp_path, state="rated")
    _pool(pp)
    client = FakeOllama()
    _round(pp, 0)
    _decide(paths, pp, 0, client)
    _round(pp, 1, cand_wins=False)
    _decide(paths, pp, 1, client)
    _round(pp, 2, cand_wins=True)
    rep, project = _decide(paths, pp, 2, client)
    assert rep["accepted"] and project.consecutive_rejections == 0 and project.champion_round == 2


def test_veto_and_slow_model_reject(tmp_path):
    paths, pp, _ = make_project(tmp_path, state="rated")
    _pool(pp)
    client = FakeOllama()
    _round(pp, 0)
    _decide(paths, pp, 0, client)
    _round(pp, 1, cand_wins=True)
    write_json(pp.round_dir(1) / "veto.json", {"veto": True})
    rep, _ = _decide(paths, pp, 1, client)
    assert not rep["accepted"] and any("vetoed" in r for r in rep["reasons"])
    _round(pp, 2, cand_wins=True, tps=5.0)
    rep, _ = _decide(paths, pp, 2, client)
    assert not rep["accepted"] and any(r.startswith("FAIL tokens_per_sec") for r in rep["reasons"])


def test_disk_pause(tmp_path, monkeypatch):
    paths, pp, _ = make_project(tmp_path, state="rated")
    _pool(pp)
    _round(pp, 0)
    monkeypatch.setattr(D, "free_gb", lambda path: defaults.DISK_RESERVE_GB + 1.0)
    rep, project = _decide(paths, pp, 0, FakeOllama())
    assert rep["accepted"] and project.state == "paused" and project.pause_reason.startswith("disk")


def test_ollama_failure_on_accept_changes_nothing(tmp_path):
    paths, pp, _ = make_project(tmp_path, state="rated")
    _round(pp, 0)
    with pytest.raises(FtmError) as e:
        _decide(paths, pp, 0, FakeOllama(fail_copy=True))
    assert e.value.code == "OLLAMA_ERROR" and e.value.retryable
    project = Project.load(pp)
    assert project.state == "rated" and project.champion_round is None
    assert not pp.ledger.exists() and not (pp.round_dir(0) / "decision.json").exists()
    assert registry_load(paths) == {"projects": {}}
    # retry succeeds
    rep, project = _decide(paths, pp, 0, FakeOllama())
    assert rep["accepted"] and len(read_jsonl(pp.ledger)) == 1


def test_prune_tolerates_missing_and_failing_deletes(tmp_path):
    _, pp, _ = make_project(tmp_path)

    class Grumpy(FakeOllama):
        def delete(self, model):
            if model.endswith("r000"):
                raise FtmError("NOT_FOUND", "model not found")
            if model.endswith("r001"):
                raise RuntimeError("disk on fire")
            return super().delete(model)

    pruned, warnings = D._prune(pp, Grumpy({"ftm-demo:r002"}), [0, 1, 2, 3])
    assert pruned == ["ftm-demo:r002"]
    assert len(warnings) == 1 and "disk on fire" in warnings[0]


# ---- feedback.md ---------------------------------------------------------------------------

def test_feedback_sections_and_no_verbatim_golden_inputs(tmp_path):
    paths, pp, _ = make_project(tmp_path, state="rated", n_golden=6)
    _pool(pp)
    _round(pp, 0)
    _decide(paths, pp, 0, FakeOllama())
    # round 1: outputs echo the input, the judge quotes it, the user comments with it
    rows = [out_row(i, output=f"Sure. {golden_input(i)} That is all.", passed=(True, False),
                    details={"starts_ok": f"no match in {golden_input(i)[:60]}"}) for i in range(6)]
    write_outputs(pp, 1, rows, tps=25.0)
    write_judgments(pp, 1, [judgment(i, 2, 3, (4, 4), "champion",
                                     evidence=f"It copies '{golden_input(i)}' instead of summarising") for i in range(6)])
    write_jsonl(pp.round_dir(1) / "ratings.jsonl", [{"id": "g000", "rating": 1, "comment": f"bad: {golden_input(0)}",
                                                     "correction": "ok fixed"}])
    write_json(pp.round_dir(1) / "plan.json", {"round": 1, "hypothesis": "more data helps", "changes": {}})
    write_json(pp.round_dir(1) / "telemetry.json", {"peak_vram_mb": 3500, "vram_total_mb": 4096, "oom_retries": 0,
                                                     "train_seconds": 600, "final_loss": 0.9,
                                                     "loss_curve": [[i, 2.0 - i * 0.08] for i in range(20)]})
    write_json(pp.round_dir(1) / "export.json", {"chosen_quant": "Q5_K_M"})
    led = read_jsonl(pp.ledger)
    append_jsonl(pp.usage_ratings, {"output_id": "u-old", "ts": "2000-01-01T00:00:00Z", "rating": 1,
                                    "comment": "ancient comment", "correction": ""})
    append_jsonl(pp.usage_ratings, {"output_id": "u1", "ts": "2999-01-01T00:00:00Z", "rating": 2,
                                    "comment": "too formal for me", "correction": "ok casual"})
    assert led
    rep, _ = _decide(paths, pp, 1, FakeOllama())
    text = (pp.round_dir(1) / "feedback.md").read_text(encoding="utf-8")
    for header in ("## Outcome", "## Acceptance criteria", "## Failing checks", "## Rubric axes",
                   "## User ratings", "## MCP usage ratings since the last round", "## Per-source quality",
                   "## Hardware", "## Suggested next change"):
        assert header in text, header
    for i in range(6):
        gi = golden_input(i)
        assert gi not in text
        assert gi[:40] not in text and gi[-40:] not in text
    assert "[...]" in text
    assert "starts_ok" in text and "6/6 items fail" in text
    assert "REJECTED" in text and "AC-003" in text
    assert "too formal for me" in text and "ancient comment" not in text
    assert "1 correction(s)" in text
    assert "Q5_K_M" in text and "85%" in text
    # the train-loss line: a steep tail in a (default) 2-epoch run is reported as replay, not under-training
    assert "- train loss: last-quarter mean 0.640, 38% lower than the quarter before (2 pass(es)" in text
    assert "re-sees rows already trained on" in text
    # usage correction since the last round drives the suggestion
    assert rep["suggestion"]["change"] == "add_feedback_rows"
    assert rep["suggestion"]["hypothesis"] in text


def test_safe_snippet_redacts_and_truncates():
    forbidden = D.forbidden_ngrams(["The quick brown fox jumps over the lazy dog", "hi there you"])
    s = D.safe_snippet("Answer: the QUICK brown fox jumps over it. Also hi there you!", forbidden)
    assert "quick" not in s.lower() and "hi there you" not in s
    assert s.startswith("Answer: [...]") and "over it" not in s or "[...]" in s
    assert D.safe_snippet("a|b\nc", set()) == "a/b c"
    long = D.safe_snippet("word " * 100, set(), limit=20)
    assert len(long) == 20 and long.endswith("…")
    assert D.safe_snippet(None, forbidden) == ""


# ---- suggest_next_change rules ---------------------------------------------------------------

STATS = {"pool": {"real": 200, "synthetic": 100, "feedback": 0}, "pool_total": 300, "usage_corrections": 0}
TEL = {"peak_vram_mb": 3000, "vram_total_mb": 4096, "oom_retries": 0, "final_loss": 0.8, "lora_r": 16,
       "batch_size": 1, "grad_accum": 16, "seq_len": 1024,
       "loss_curve": [[i, 1.0] for i in range(20)],
       "train_config": {"epochs": 2, "learning_rate": 2e-4, "lora_r": 16, "batch_size": 1, "grad_accum": 16,
                        "seq_len": 1024}}
M = {"score": 0.7, "by_check": {"max_chars": 1.0}, "by_rubric": {"accuracy": {"mean": 4.2}},
     "by_source": {"real": {"score": 0.7}, "synthetic": {"score": 0.72}}}
CM = {"score": 0.69}


def _s(metrics=None, champ=CM, tel=TEL, hist=(), stats=STATS):
    return D.suggest_next_change(metrics or M, champ, tel, list(hist), stats)


def test_suggest_returns_exactly_one_change_with_hypothesis():
    s = _s()
    assert set(s) == {"change", "changes", "hypothesis", "rationale"}
    assert s["change"] == "targeted_data:lowest_items" and s["hypothesis"].endswith(".")


def test_suggest_rule_priority():
    assert _s(stats={**STATS, "pool_total": 10})["change"] == "add_data"
    tel = {**TEL, "oom_retries": defaults.MAX_OOM_RETRIES}
    assert _s(tel=tel)["changes"] == {"seq_len": 512, "grad_accum": 32}
    tel = {**TEL, "oom_retries": 2, "train_config": {**TEL["train_config"], "batch_size": 4, "grad_accum": 4}}
    assert _s(tel=tel)["changes"] == {"batch_size": 2, "grad_accum": 8}
    assert _s(stats={**STATS, "usage_corrections": 3})["change"] == "add_feedback_rows"
    gap = {**M, "by_source": {"real": {"score": 0.4}, "synthetic": {"score": 0.8}}}
    assert _s(gap)["change"] == "add_real_data"
    assert _s(champ=None, tel={})["change"] == "first_finetune"
    failing = {**M, "by_check": {"max_chars": 1.0, "json_valid": 0.6}}
    s = _s(failing)
    assert s["change"] == "targeted_data:check:json_valid" and "40% of eval answers fail" in s["rationale"]


def test_suggest_training_dynamics():
    overfit = {**TEL, "final_loss": 0.05, "loss_curve": [[i, 0.05] for i in range(20)]}
    s = _s({**M, "score": 0.5}, champ={"score": 0.7}, tel=overfit)
    assert s["change"] == "epochs-1" and s["changes"] == {"epochs": 1}
    # a low LAST step on a curve that sits high is batch noise, not overfitting
    noisy_end = {**TEL, "final_loss": 0.05, "loss_curve": [[i, 1.0] for i in range(19)] + [[19, 0.05]]}
    assert _s({**M, "score": 0.5}, champ={"score": 0.7}, tel=noisy_end)["change"] != "epochs-1"
    # no curve -> fall back to the reported final loss
    assert _s({**M, "score": 0.5}, champ={"score": 0.7},
              tel={**overfit, "loss_curve": []})["change"] == "epochs-1"
    rising = {**TEL, "loss_curve": [[i, 1.0 - 0.04 * i] for i in range(15)] + [[15 + i, 1.0] for i in range(5)]}
    s = _s(tel=rising)
    assert s["change"] == "lr*0.5" and s["changes"] == {"learning_rate": 1e-4}
    # a 1-epoch run whose loss is still falling, well above the overfit level: under-trained
    falling = {**TEL, "loss_curve": [[i, 2.0 - 0.08 * i] for i in range(20)],
               "train_config": {**TEL["train_config"], "epochs": 1}}
    s = _s(tel=falling)
    assert s["change"] == "epochs+1" and s["changes"] == {"epochs": 2}
    # same change already tried and rejected -> next rule
    s = _s(tel=falling, hist=[{"round": 1, "changes": {"epochs": 2}, "accepted": False}])
    assert s["change"] != "epochs+1"
    # the same curve in a 2-epoch run: the last quarter re-sees trained rows, so the drop is replay, not underfit
    replayed = {**falling, "train_config": {**TEL["train_config"], "epochs": 2}}
    sig = D._loss_signals(replayed["loss_curve"], 2)
    assert not sig["underfit"] and sig["replay_drop"] and sig["tail_drop"] >= 0.10
    assert _s(tel=replayed)["change"] != "epochs+1"
    # epochs and lr come from telemetry when train_config lacks them (real telemetry.json has them at top level);
    # values that differ from the defaults (2 epochs, 2e-4) prove the fallback is read
    no_cfg = {**falling, "train_config": {}, "epochs": 1}
    s = _s(tel=no_cfg)
    assert s["change"] == "epochs+1" and s["changes"] == {"epochs": 2}
    rising_lr = {**rising, "train_config": {}, "learning_rate": 1e-4}
    assert _s(tel=rising_lr)["changes"] == {"learning_rate": 5e-5}
    # max_steps caps the run: passes = steps / ceil(rows / 16). 40 steps on 1000 rows (63 steps/epoch) stay inside
    # epoch 1, so a real tail drop counts even with epochs=2, but an epochs change would be a no-op -> not suggested
    capped = {**falling, "train_config": {}, "epochs": 2, "max_steps": 40, "steps": 40, "rows": 1000}
    assert D._passes(capped, 2) < 1
    assert D._loss_signals(capped["loss_curve"], D._passes(capped, 2))["underfit"]
    assert _s(tel=capped)["change"] != "epochs+1"
    # 100 steps on 300 rows (19 steps/epoch) is ~5 passes although epochs=1: replay, not underfit
    many = {**falling, "train_config": {}, "epochs": 1, "max_steps": 100, "steps": 100, "rows": 300}
    assert D._passes(many, 1) > 5 and D._loss_signals(many["loss_curve"], D._passes(many, 1))["replay_drop"]
    # a 1-epoch run already below the overfit level is not under-trained, however steep the tail
    low = {**falling, "loss_curve": [[i, 0.3 - 0.012 * i] for i in range(20)]}
    sig = D._loss_signals(low["loss_curve"], 1)
    assert sig["tail_drop"] >= 0.10 and sig["tail_mean"] < 0.15 and not sig["underfit"]
    # round 10 of the demo: 2 epochs, tail mean 0.109 after a 19% drop inside epoch 2 -> no epochs+1
    r010 = [0.97, 0.79, 0.77, 0.6, 0.45, 0.33, 0.27, 0.24, 0.2, 0.21, 0.19, 0.18, 0.17, 0.16, 0.17, 0.15,
            0.16, 0.14, 0.15, 0.15, 0.14, 0.13, 0.14, 0.12, 0.13, 0.14, 0.12, 0.14, 0.13, 0.14, 0.11, 0.13,
            0.12, 0.13, 0.14, 0.11, 0.12, 0.13, 0.11, 0.11, 0.12, 0.11, 0.1, 0.1, 0.1, 0.08]
    sig = D._loss_signals([[i + 1, v] for i, v in enumerate(r010)], 2)
    assert not sig["underfit"] and sig["tail_mean"] < 0.15
    # round 7 of the demo: per-step loss flat around 0.12 with +-30% batch noise and a last step at
    # 0.069; quarter means 0.125 -> 0.121 (3%), so it is converged, not undertrained
    r007 = [0.165, 0.13, 0.105, 0.117, 0.124, 0.099, 0.122, 0.117, 0.09, 0.139, 0.128, 0.157, 0.132, 0.069]
    flat = {**TEL, "loss_curve": [[i, v] for i, v in enumerate(r007 * 4)]}
    sig = D._loss_signals(flat["loss_curve"])
    assert not sig["underfit"] and not sig["unstable"] and abs(sig["tail_drop"]) < 0.10
    assert _s(tel=flat)["change"] != "epochs+1"
    # a spike mid-run that settles on a higher plateau is unstable even with a flat last half: the loss
    # held 0.3 for a stretch (steps 6-15), then jumped to a noisy 0.6 and stayed there
    plateau = ([1.0 - 0.12 * i for i in range(6)] + [0.3] * 10
               + [0.6 + (0.09 if i % 2 else -0.09) for i in range(24)])
    sig = D._loss_signals([[i, v] for i, v in enumerate(plateau)])
    assert sig["unstable"] and not sig["underfit"]
    assert _s(tel={**TEL, "loss_curve": [[i, v] for i, v in enumerate(plateau)]})["change"] == "lr*0.5"


def test_suggest_rubric_and_rank_up():
    weak = {**M, "by_rubric": {"accuracy": {"mean": 2.5}, "style": {"mean": 4.5}}}
    assert _s(weak)["change"] == "targeted_data:rubric:accuracy"
    hist = [{"round": 1, "changes": {}, "accepted": False}, {"round": 2, "changes": {}, "accepted": False}]
    tel = {**TEL, "peak_vram_mb": 2000}
    s = _s(tel=tel, hist=hist)
    assert s["change"] == "rank_up" and s["changes"] == {"lora_r": 32, "lora_alpha": 64}
    assert _s(tel={**TEL, "peak_vram_mb": 4000}, hist=hist)["change"] == "targeted_data:lowest_items"
    # a GPU that also drives the display: 2000 MB is under half the card, but most of what was free when the run
    # started -> no headroom for a bigger adapter
    tight = {**tel, "vram_total_mb": 4096, "vram_free_mb": 2600, "os": "windows"}
    assert _s(tel=tight, hist=hist)["change"] == "targeted_data:lowest_items"
    roomy = {**tel, "vram_total_mb": 4096, "vram_free_mb": 3900, "os": "windows"}
    assert _s(tel=roomy, hist=hist)["change"] == "rank_up"


def test_feedback_groups_checks_failing_on_the_same_items(tmp_path):
    paths, pp, _ = make_project(tmp_path, state="rated")
    _pool(pp)
    rows = [out_row(i, output="nope", passed=(False, False)) if i < 3 else out_row(i) for i in range(8)]
    write_outputs(pp, 0, rows)
    write_jsonl(pp.round_dir(0) / "ratings.jsonl", [])
    _decide(paths, pp, 0, FakeOllama())
    text = (pp.round_dir(0) / "feedback.md").read_text(encoding="utf-8")
    assert "**max_chars**, **starts_ok**: 3/8 items fail together" in text
    assert "at most 80 characters; output must match /^ok/" in text
    assert "training: none this round" in text


def _fm(got, want):
    return f"items[].owner: overlap 0.50 < 0.8 ({got} values vs {want} in reference)"


def test_failure_shapes_classify_field_match_failures():
    outs = [{"checks": {"owners": False}, "check_details": {"owners": _fm(4, 3)}},
            {"checks": {"owners": False}, "check_details": {"owners": _fm(3, 2)}},
            {"checks": {"owners": False}, "check_details": {"owners": _fm(1, 3)}},
            {"checks": {"owners": False}, "check_details": {"owners": _fm(2, 2)}},
            {"checks": {"owners": True}, "check_details": {"owners": _fm(9, 1)}},       # passed: not a failure
            {"checks": {"json_valid": False}, "check_details": {"json_valid": "no JSON"}},  # no counts
            "junk"]
    assert D.failure_shapes(outs) == {"owners": {"extra": 2, "missing": 1, "wrong": 1}}
    assert D.dominant_shape({"extra": 2, "missing": 1, "wrong": 1}) == ("extra", 2, 4)
    assert D.dominant_shape({"extra": 1, "missing": 1, "wrong": 1}) is None  # no shape is half
    assert D.dominant_shape({}) is None and D.failure_shapes(None) == {}


def test_suggest_targets_how_the_worst_check_fails():
    m = {**M, "by_check": {"owners": 0.5, "json_valid": 1.0}}
    s = D.suggest_next_change(m, CM, TEL, [], STATS, check_shapes={"owners": {"extra": 15, "missing": 3, "wrong": 2}})
    assert s["change"] == "targeted_data:check:owners:extra"
    assert "look-alikes that do not" in s["hypothesis"] and "15 of 20" in s["rationale"]
    s = D.suggest_next_change(m, CM, TEL, [], STATS, check_shapes={"owners": {"extra": 1, "missing": 5, "wrong": 0}})
    assert s["change"] == "targeted_data:check:owners:missing" and "list all of them" in s["hypothesis"]
    # no counts (or no dominant shape): the generic suggestion as before
    assert D.suggest_next_change(m, CM, TEL, [], STATS)["change"] == "targeted_data:check:owners"
    # after a rejected training-change round the target is the champion's worst check, not the rejected model's
    hist = [{"round": 3, "changes": {"learning_rate": 1e-4}, "accepted": False}]
    champ = {**CM, "by_check": {"owners": 0.625, "json_valid": 0.4}}
    s = D.suggest_next_change(m, champ, TEL, hist, STATS)
    assert s["change"] == "targeted_data:check:json_valid" and "the champion's most-failed check" in s["rationale"]
    # right after a rejected data round the check-targeted data is not suggested again, whatever its shape (the
    # fallback asks for data of a different kind)
    hist = [{"round": 2, "changes": {}, "accepted": False}]
    s = D.suggest_next_change(m, CM, TEL, hist, STATS, check_shapes={"owners": {"extra": 9, "missing": 0, "wrong": 0}})
    assert not s["change"].startswith("targeted_data:check")


def test_feedback_shows_the_shape_of_count_failures(tmp_path):
    paths, pp, _ = make_project(tmp_path, state="rated")
    _pool(pp)
    rows = [out_row(i, passed=(True, False), details={"starts_ok": _fm(4, 3)}) if i < 3 else out_row(i)
            for i in range(8)]
    rows[0]["check_details"]["starts_ok"] = _fm(1, 3)
    write_outputs(pp, 0, rows)
    write_jsonl(pp.round_dir(0) / "ratings.jsonl", [])
    _decide(paths, pp, 0, FakeOllama())
    text = (pp.round_dir(0) / "feedback.md").read_text(encoding="utf-8")
    assert ("shape of the 3 `starts_ok` failures: 2 list more values than the reference (invented or "
            "over-extracted entries), 1 fewer (missed entries), 0 as many but wrong values") in text


# ---- review fixes ----------------------------------------------------------------------------

def test_data_stats_pool_excludes_golden_rows_kept_in_data_files(tmp_path):
    _, pp, _ = make_project(tmp_path, n_golden=40)
    golden = read_jsonl(pp.golden)
    extra = [{"id": f"r{i}", "source": "real", "messages": [{"role": "user", "content": f"unrelated request {i}"},
                                                            {"role": "assistant", "content": "ok"}]}
             for i in range(20)]
    write_jsonl(pp.source_dir("real") / "notes.jsonl", golden + extra)  # freeze-golden leaves rows in place
    write_json(pp.golden_lock, {"ids": [g["id"] for g in golden], "sha256": sha256_file(pp.golden), "count": 40})
    stats = D.gather_data_stats(pp, [])
    assert stats["pool_total"] == 20 and stats["pool"]["real"] == 20
    # 20 trainable rows < MIN_TRAIN_ROWS: the suggestion must ask for data
    assert D.suggest_next_change(M, CM, TEL, [], stats)["change"] == "add_data"


def test_suggested_hypothesis_is_safe_to_paste_into_a_shell_command():
    failing = {**M, "by_check": {"json_valid": 0.5}}
    for s in (_s(failing), _s({**M, "by_rubric": {"accuracy": {"mean": 2.0}}})):
        assert not any(ch in s["hypothesis"] for ch in '`"$'), s["hypothesis"]
    assert D.shell_safe('a `b` "c" $d') == "a 'b' 'c' d"


def test_prune_removes_interrupted_export_leftovers(tmp_path):
    _, pp, _ = make_project(tmp_path)
    tmp = pp.round_dir(1) / "export_tmp" / "merged"
    tmp.mkdir(parents=True)
    (tmp / "model.safetensors").write_bytes(b"x")
    (pp.round_dir(1) / "eval").mkdir(parents=True)
    (pp.round_dir(1) / "eval" / "outputs.jsonl").write_text("{}\n", encoding="utf-8")
    D._prune(pp, FakeOllama(), [1])
    assert not (pp.round_dir(1) / "export_tmp").exists()
    assert (pp.round_dir(1) / "eval" / "outputs.jsonl").exists()  # eval results are kept


def test_feedback_shows_judge_evidence_with_the_ab_mapping(tmp_path):
    """Review ml#1: evidence written about slot A must not read as the candidate's when A was the champion."""
    paths, pp, _ = make_project(tmp_path, state="rated", n_golden=6)
    _pool(pp)
    _round(pp, 0)
    _decide(paths, pp, 0, FakeOllama())
    _round(pp, 1)
    # a judgments.jsonl recorded before evidence was prefixed: the key says A was the champion
    write_judgments(pp, 1, [judgment(i, 3, 4, (4, 4), "champion", evidence="accuracy A: Tom due Friday invented")
                            for i in range(6)])
    write_json(pp.round_dir(1) / "judge" / "key.json",
               {"round": 1, "items": {f"g{i:03d}": {"A": "champion", "B": "candidate"} for i in range(6)}})
    _decide(paths, pp, 1, FakeOllama())
    text = (pp.round_dir(1) / "feedback.md").read_text(encoding="utf-8")
    rubric = text.split("## Rubric axes", 1)[1].split("## ", 1)[0]
    lines = [ln for ln in rubric.splitlines() if "Tom due Friday" in ln]
    assert lines and all("[A=champion, B=candidate] accuracy A:" in ln for ln in lines)
    assert not any("scored 3: accuracy A" in ln for ln in lines)


def test_missing_round_model_points_to_reexport(tmp_path):
    """Review state#1: in `rated`, plain `ftm export` is WRONG_STATE; the hint must say --reexport."""
    paths, pp, _ = make_project(tmp_path, state="rated", n_golden=10)
    _pool(pp)
    _round(pp, 0)

    class Missing(FakeOllama):
        def copy(self, source, destination):
            raise FtmError("MODEL_MISSING", f"Ollama has no model {source}.", hint="old hint")
    with pytest.raises(FtmError) as e:
        _decide(paths, pp, 0, Missing())
    assert e.value.code == "MODEL_MISSING" and "ftm export --reexport --round 0 --project demo" in e.value.hint
    assert e.value.next_actions == ["ftm export --reexport --round 0 --project demo"]
    fallback = D._HttpOllama()
    fallback._request = lambda method, path, body: type("R", (), {"status_code": 404})()
    with pytest.raises(FtmError) as e:
        fallback.copy("ftm-demo:r000", "ftm-demo:latest")
    assert e.value.code == "MODEL_MISSING" and "ftm export --reexport" in e.value.hint


def test_suggest_does_not_repeat_a_just_rejected_data_change():
    failing = {**M, "by_check": {"max_chars": 1.0, "owners": 0.6}}
    hist = [{"round": 1, "changes": {}, "accepted": True}, {"round": 2, "changes": {}, "accepted": False}]
    # with a training signal: the training rule wins instead of more of the same data
    falling = {**TEL, "loss_curve": [[i, 2.0 - 0.08 * i] for i in range(20)],
               "train_config": {**TEL["train_config"], "epochs": 1}}
    s = _s(failing, tel=falling, hist=hist)
    assert s["change"] == "epochs+1"
    # nothing else applies: the fallback is data again, but it says to change the kind of data
    s = _s(failing, hist=hist)
    assert s["change"].startswith("targeted_data") and "DIFFERENT kind" in s["rationale"]
    # after an accepted data round the targeted rule is still first
    ok_hist = [{"round": 1, "changes": {}, "accepted": True}]
    assert _s(failing, tel=falling, hist=ok_hist)["change"] == "targeted_data:check:owners"


# ---- golden extensions ---------------------------------------------------------------------

EXT_INPUTS = ["Standup recap: Priya owns the vendor contract renewal and wants legal review before March ends.",
              "Retro summary: Omar will rewrite the onboarding checklist and pair with two new hires next sprint."]


def _lock_core(pp):
    write_json(pp.golden_lock, {"sha256": sha256_file(pp.golden), "count": 10,
                                "ids": [g["id"] for g in read_jsonl(pp.golden)]})


def _extend(pp, tmp_path):
    from ftm.data import extend_golden
    src = tmp_path / "ext1.jsonl"
    write_jsonl(src, [{"id": f"x{i:03d}", "source": "real",
                       "messages": [{"role": "user", "content": t}, {"role": "assistant", "content": f"ok ext {i}"}]}
                      for i, t in enumerate(EXT_INPUTS)])
    return extend_golden(pp, None, src, "ext1")


def _ext_rows(r, passed=True):
    return [{**out_row(i, output=f"ok r{r} x{i}", passed=(True, passed)), "id": f"x{i:03d}", "input": t,
             "golden_set": "ext1"} for i, t in enumerate(EXT_INPUTS)]


def _with_versions(pp, r, versions):
    path = pp.round_dir(r) / "eval" / "summary.json"
    write_json(path, {**read_json(path), "golden_versions": versions})


def test_decide_refuses_mismatched_golden_versions_then_accepts_matched(tmp_path):
    from ftm.data import golden_versions
    paths, pp, _ = make_project(tmp_path, state="rated", n_golden=10)
    _lock_core(pp)
    _pool(pp)
    client = FakeOllama({"ftm-demo:r000", "ftm-demo:r001"})
    _round(pp, 0)
    _decide(paths, pp, 0, client)  # champion: evaluated before the extension (legacy summary)
    _extend(pp, tmp_path)
    _round(pp, 1, cand_wins=True)
    rows = [out_row(i, output=f"ok r1 {i}", passed=(True, i != 0)) for i in range(10)] + _ext_rows(1)
    write_outputs(pp, 1, rows)
    _with_versions(pp, 1, golden_versions(pp))
    write_judgments(pp, 1, [judgment(i, 4, 4, (3, 3), "candidate") for i in range(10)]
                    + [{**judgment(0, 4, 4, (3, 3), "champion"), "id": f"x{i:03d}"} for i in range(2)])
    with pytest.raises(FtmError) as e:
        _decide(paths, pp, 1, client)
    assert e.value.code == "GOLDEN_MISMATCH" and "ftm eval --champion" in e.value.hint
    assert e.value.next_actions == ["ftm eval --champion"]
    assert not (pp.round_dir(1) / "metrics.json").exists() and not (pp.round_dir(1) / "decision.json").exists()
    assert Project.load(pp).champion_round == 0 and client.copies == [("ftm-demo:r000", "ftm-demo:latest")]

    # `ftm eval --champion` re-evaluated round 0 on the extended exam: now the rounds compare
    write_outputs(pp, 0, [out_row(i, output=f"ok r0 {i}", passed=(True, i != 0)) for i in range(10)] + _ext_rows(0))
    _with_versions(pp, 0, golden_versions(pp))
    rep, project = _decide(paths, pp, 1, client)
    assert rep["accepted"] and project.champion_round == 1
    m = read_json(pp.round_dir(1) / "metrics.json")
    assert m["golden_versions"] == golden_versions(pp) and m["n"] == 12
    core, ext = m["by_golden_set"]["core"], m["by_golden_set"]["ext1"]
    assert core["n"] == 10 and ext["n"] == 2 and ext["check_pass_rate"] == 1.0
    assert core["pairwise"] == {"wins": 10, "losses": 0, "ties": 0, "sign_test_p": pytest.approx(0.001, abs=1e-3)}
    assert ext["pairwise"]["losses"] == 2 and ext["win_rate"] == 0.0 and core["win_rate"] == 1.0
    assert set(ext["by_source"]) == {"real"}


def test_decide_recomputes_champion_metrics_after_its_reeval(tmp_path, monkeypatch):
    from ftm.data import golden_versions
    paths, pp, _ = make_project(tmp_path, state="rated", n_golden=10)
    _lock_core(pp)
    _pool(pp)
    client = FakeOllama({"ftm-demo:r000", "ftm-demo:r001"})
    _round(pp, 0)
    _decide(paths, pp, 0, client)
    assert read_json(pp.round_dir(0) / "metrics.json")["golden_versions"] == golden_versions(pp)
    _extend(pp, tmp_path)
    write_outputs(pp, 0, [out_row(i, output=f"ok r0 {i}") for i in range(10)] + _ext_rows(0, passed=False))
    _with_versions(pp, 0, golden_versions(pp))
    _round(pp, 1, cand_wins=True)
    write_outputs(pp, 1, [out_row(i, output=f"ok r1 {i}") for i in range(10)] + _ext_rows(1))
    _with_versions(pp, 1, golden_versions(pp))
    seen = []
    real = D.compute_metrics
    monkeypatch.setattr(D, "compute_metrics", lambda pp_, spec_, r: seen.append(r) or real(pp_, spec_, r))
    _decide(paths, pp, 1, client)
    assert seen == [1, 0]  # round 0's metrics.json describes the old exam: recomputed, not reused


def test_legacy_summary_counts_as_core_only(tmp_path):
    from ftm.data import eval_golden_versions
    paths, pp, _ = make_project(tmp_path, state="rated", n_golden=10)
    _lock_core(pp)
    core = read_json(pp.golden_lock)["sha256"]
    _pool(pp)
    client = FakeOllama({"ftm-demo:r000", "ftm-demo:r001"})
    _round(pp, 0)
    _decide(paths, pp, 0, client)
    _round(pp, 1, cand_wins=True)
    _with_versions(pp, 1, {"core": core})  # new-style summary, same exam as the legacy champion's
    assert eval_golden_versions(pp, 0, read_json(pp.round_dir(0) / "eval" / "summary.json")) == {"core": core}
    rep, _ = _decide(paths, pp, 1, client)
    assert rep["accepted"]
    # a legacy summary takes the core sha its round's data was built against, when there is a manifest
    s1 = pp.round_dir(1) / "eval" / "summary.json"
    write_json(s1, {k: v for k, v in read_json(s1).items() if k != "golden_versions"})
    write_json(pp.round_dir(1) / "data_manifest.json", {"golden_sha256": "f" * 64})
    assert eval_golden_versions(pp, 1, {"n": 10}) == {"core": "f" * 64}
    _round(pp, 2, cand_wins=True)
    _with_versions(pp, 2, {"core": core})
    with pytest.raises(FtmError) as e:  # round 1 (champion now) was built against another core
        _decide(paths, pp, 2, client)
    assert e.value.code == "GOLDEN_MISMATCH"


def test_feedback_never_quotes_extension_inputs(tmp_path):
    paths, pp, _ = make_project(tmp_path, state="rated", n_golden=10)
    _lock_core(pp)
    _pool(pp)
    _extend(pp, tmp_path)
    _round(pp, 0)  # outputs cover the core items only, so the extension inputs come from the exam files
    append_jsonl(pp.usage_ratings, {"output_id": "u1", "ts": "2999-01-01T00:00:00Z", "rating": 2,
                                    "comment": f"see {EXT_INPUTS[0]}", "correction": ""})
    _decide(paths, pp, 0, FakeOllama())
    text = (pp.round_dir(0) / "feedback.md").read_text(encoding="utf-8")
    assert EXT_INPUTS[0] not in text and EXT_INPUTS[0][:40] not in text and "[...]" in text
    assert D.gather_data_stats(pp, [])["golden"] == 12


def test_data_stats_fallback_subtracts_only_core_items(tmp_path, monkeypatch):
    _, pp, _ = make_project(tmp_path, n_golden=10)
    golden = read_jsonl(pp.golden)
    extra = [{"id": f"r{i}", "source": "real", "messages": [{"role": "user", "content": f"unrelated request {i}"},
                                                            {"role": "assistant", "content": "ok"}]}
             for i in range(20)]
    write_jsonl(pp.source_dir("real") / "notes.jsonl", golden + extra)  # core rows stay in the data files
    _lock_core(pp)
    _extend(pp, tmp_path)  # extension rows live in data/golden_ext1.jsonl, outside the raw counts

    def broken(pp_):
        raise FtmError("GOLDEN_TAMPERED", "x")
    monkeypatch.setattr("ftm.data.data_stats", broken)
    stats = D.gather_data_stats(pp, [])
    assert stats["pool_total"] == 20 and stats["golden"] == 12
