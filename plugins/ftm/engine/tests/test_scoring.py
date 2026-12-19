from __future__ import annotations

import pytest
from g_round_fixtures import judgment, make_project, out_row, spec, write_judgments, write_outputs

from ftm import defaults
from ftm.scoring import (
    accept_rule,
    aggregate,
    compute_metrics,
    criteria_status,
    item_scores,
    judge_norm,
    metric_value,
    min_tokens_per_sec,
    check_noise,
    rubric_axes,
    sign_test_p,
)
from ftm.util import FtmError, write_json, write_jsonl

AXES = rubric_axes(spec())


def test_judge_norm_is_weighted_and_normalised():
    assert judge_norm({"accuracy": 5, "style": 1}, AXES) == pytest.approx(2 / 3, abs=1e-4)
    assert judge_norm({"accuracy": 1, "style": 1}, AXES) == 0.0
    assert judge_norm({"accuracy": 5, "style": 5}, AXES) == 1.0
    assert judge_norm({}, AXES) is None
    assert judge_norm(None, AXES) is None
    # without a rubric every provided score counts equally
    assert judge_norm({"x": 3}, []) == 0.5


def test_item_scores_user_rating_overrides_judge_and_score_formula():
    outs = [out_row(0, passed=(True, False)), out_row(1), out_row(2)]
    js = {"g000": judgment(0, 5, 5, champ=(3, 3), pref="candidate"),
          "g001": judgment(1, 1, 1, champ=(5, 5), pref="champion"),
          "g002": judgment(2, 3, 3, champ=(3, 3), pref="tie")}
    ratings = {"g000": {"id": "g000", "rating": 1}, "g001": {"id": "g001", "rating": 5}}
    rows = {r["id"]: r for r in item_scores(outs, js, ratings, AXES)}
    # g000: user 1 -> quality 0; check_score 0.5 -> score 0.25; user loss overrides judge win
    assert rows["g000"]["quality"] == 0.0
    assert rows["g000"]["score"] == 0.25
    assert rows["g000"]["preference"] == "champion"
    # g001: user 5 overrides judge 1s and the judge's preference
    assert rows["g001"]["quality"] == 1.0
    assert rows["g001"]["preference"] == "candidate"
    # g002: judge only, 3/3 -> 0.5; checks all pass -> 0.75
    assert rows["g002"]["quality"] == 0.5
    assert rows["g002"]["score"] == 0.75
    assert rows["g002"]["preference"] == "tie"


def test_item_scores_without_checks_uses_quality_and_without_quality_uses_checks():
    no_checks = {"id": "x", "source": "real", "output": "a", "checks": {}, "check_pass": True, "check_score": 1.0}
    rows = item_scores([no_checks], {"x": {"id": "x", "candidate_scores": {"accuracy": 3, "style": 3}}}, {}, AXES)
    assert rows[0]["score"] == 0.5
    rows = item_scores([out_row(0, passed=(True, False))], {}, {}, AXES)
    assert rows[0]["quality"] is None and rows[0]["score"] == 0.5


def test_aggregate_win_rate_agreement_by_source_and_rubric():
    outs = [out_row(0), out_row(1, source="synthetic"), out_row(2), out_row(3, passed=(False, False))]
    js = {"g000": judgment(0, 5, 5, (1, 1), "candidate"), "g001": judgment(1, 1, 1, (5, 5), "champion"),
          "g002": judgment(2, 3, 3, (3, 3), "tie"), "g003": judgment(3, 5, 3, (1, 1), "candidate")}
    ratings = {"g000": {"rating": 5}, "g002": {"rating": 1}}
    items = item_scores(outs, js, ratings, AXES)
    agg = aggregate(items, js, AXES)
    # g000 win, g001 loss, g002 user-loss (rating 1), g003 win -> 2/4
    assert agg["win_rate"] == 0.5 and agg["n_pairwise"] == 4
    # reporting: 2 wins / 2 losses / 0 ties; P(>=2 of 4 | equal) = 11/16; real 2 of 3 won, synthetic lost
    assert agg["pairwise"] == {"wins": 2, "losses": 2, "ties": 0, "sign_test_p": 0.6875}
    assert agg["by_source"]["real"]["win_rate"] == 0.6667 and agg["by_source"]["synthetic"]["win_rate"] == 0.0
    # agreement: g000 judge 1.0 vs user 1.0 -> 0; g002 judge 0.5 vs user 0 -> 0.5 => 1 - 0.25
    assert agg["judge_user_agreement"] == 0.75
    assert agg["check_pass_rate"] == 0.75
    assert set(agg["by_source"]) == {"real", "synthetic"} and agg["by_source"]["synthetic"]["n"] == 1
    assert agg["by_rubric"]["accuracy"]["mean"] == 3.5 and agg["by_rubric"]["accuracy"]["norm"] == 0.625
    assert agg["by_rubric"]["accuracy"]["champion_mean"] == 2.5
    assert agg["by_check"]["starts_ok"] == 0.75
    assert agg["n_judged"] == 4 and agg["n_rated"] == 2


def test_round0_has_no_win_rate():
    outs = [out_row(0)]
    js = {"g000": judgment(0, 4, 4)}
    agg = aggregate(item_scores(outs, js, {"g000": {"rating": 5}}, AXES), js, AXES)
    assert agg["win_rate"] is None and agg["n_pairwise"] == 0
    assert agg["pairwise"]["sign_test_p"] is None and agg["by_source"]["real"]["win_rate"] is None


def test_sign_test_p():
    assert sign_test_p(0, 0) is None
    assert sign_test_p(12, 5) == 0.0717  # the demo champion's own acceptance: not clearly better
    assert sign_test_p(9, 9) == 0.5927 and sign_test_p(5, 0) == 0.0312 and sign_test_p(0, 3) == 1.0


def test_metric_value_and_criteria_status():
    m = {"check_pass_rate": 0.9, "quality": None, "score": 0.7, "win_rate": 0.6,
         "by_rubric": {"accuracy": {"mean": 4.0, "norm": 0.75}},
         "by_check": {"max_chars": 1.0, "starts_ok": 0.8}}
    s = spec()
    assert metric_value(m, "rubric:accuracy", 0.7) == 0.75
    assert metric_value(m, "rubric:accuracy", 3.5) == 4.0  # legacy 1-5 threshold
    assert metric_value(m, "check:starts_ok", 0.9, s) == 0.8
    assert metric_value(m, "check:regex", 0.9, s) == 0.8  # unique check of that type (graders)
    assert metric_value({"by_check": {"regex:starts_ok": 0.7}}, "check:starts_ok") == 0.7  # legacy type:name keys
    assert metric_value(m, "check:max_chars") == 1.0
    assert metric_value(m, "check:nope", 0.5, s) is None
    assert metric_value(m, "win_rate") == 0.6
    st = criteria_status(m, s)
    assert st["AC-001"] == {**st["AC-001"], "value": 0.9, "met": True}
    assert st["AC-002"]["met"] is True
    assert st["AC-003"]["met"] is False
    assert st["AC-004"]["value"] is None and st["AC-004"]["met"] is None  # not measured != failed


def test_min_tokens_per_sec_from_spec_or_default():
    assert min_tokens_per_sec(spec()) == 15
    assert min_tokens_per_sec(spec(targets={})) == defaults.MIN_TOKENS_PER_SEC


CHAMP = {"check_pass_rate": 0.9, "score": 0.6, "win_rate": None}


def _cand(**kw):
    base = {"check_pass_rate": 0.9, "score": 0.7, "win_rate": 0.7, "n_pairwise": 10, "tokens_per_sec": 30.0}
    base.update(kw)
    return base


def test_accept_rule_all_pass():
    ok, reasons = accept_rule(_cand(), CHAMP, spec(), veto=False)
    assert ok and all(r.startswith("PASS") for r in reasons)


@pytest.mark.parametrize("kw,needle", [
    ({"check_pass_rate": 0.87}, "check_pass_rate"),
    ({"win_rate": 0.5}, "win_rate"),
    ({"tokens_per_sec": 10.0}, "tokens_per_sec"),
    ({"tokens_per_sec": None}, "not measured"),
])
def test_accept_rule_failures(kw, needle):
    ok, reasons = accept_rule(_cand(**kw), CHAMP, spec(), veto=False)
    assert not ok
    assert any(r.startswith("FAIL") and needle in r for r in reasons)


def test_accept_rule_tolerance_boundary_and_veto():
    ok, _ = accept_rule(_cand(check_pass_rate=0.88), CHAMP, spec(), veto=False)
    assert ok  # exactly champion - 0.02
    ok, reasons = accept_rule(_cand(), CHAMP, spec(), veto=True)
    assert not ok and any("vetoed" in r for r in reasons)


def _outs(passes, fracs=None, k=1):
    return [{"id": f"g{i:03d}", "check_pass": p,
             **({"check_pass_frac": fracs[i], "n_samples": k} if fracs else {})} for i, p in enumerate(passes)]


def test_check_noise_is_none_without_sampled_answers():
    """Greedy decoding / one answer per item on both sides: there is no sampling noise to allow for."""
    assert check_noise(_outs([True, False] * 20), _outs([False, True] * 20)) is None
    assert check_noise([], _outs([True])) is None


def test_check_noise_ignores_churn_between_models():
    """Items the two models deterministically pass/fail differently are real change, not noise:
    breaking 15 and fixing 8 of 40 with every answer agreeing gives no slack beyond the flat 0.02."""
    champ = [True] * 30 + [False] * 10
    cand = [False] * 15 + [True] * 15 + [True] * 8 + [False] * 2
    n = check_noise(_outs(cand, [1.0 if c else 0.0 for c in cand], k=3), _outs(champ))
    assert n["se"] == 0 and n["margin"] == defaults.CHECK_PASS_TOLERANCE
    ok, _ = accept_rule(_cand(check_pass_rate=0.575, check_noise=n), {**CHAMP, "check_pass_rate": 0.75}, spec(), False)
    assert not ok


def test_check_noise_from_within_item_variance_and_borrowing():
    # 6 flaky items passing 2 of 3 answers, the rest stable; champion answered once (borrows the variance).
    fracs = [0.6667] * 6 + [1.0] * 34
    n = check_noise(_outs([True] * 40, fracs, k=3), _outs([True] * 40))
    v = 0.6667 * 0.3333 * 3 / 2  # unbiased per-answer variance of a 2-of-3 item
    expected_se = (6 * (v / 3 + v / 1)) ** 0.5 / 40
    assert n["answers"] == {"candidate": 3, "champion": 1} and n["n"] == 40
    assert n["se"] == pytest.approx(expected_se, abs=1e-3)
    assert n["margin"] == pytest.approx(defaults.CHECK_NOISE_Z * expected_se, abs=1e-3)
    both = check_noise(_outs([True] * 40, fracs, k=3), _outs([True] * 40, fracs, k=3))
    assert both["se"] == pytest.approx((6 * 2 * v / 3) ** 0.5 / 40, abs=1e-3)  # both sides sampled
    extra = _outs([True] * 3, [0.6667, 1.0, 1.0], k=3) + [{"id": "only-candidate", "check_pass": False}]
    assert check_noise(extra, _outs([True] * 3))["n"] == 3  # unpaired items are left out


def test_accept_rule_widens_check_tolerance_to_sampling_noise():
    noisy = {"n": 40, "se": 0.06, "margin": 0.0984, "answers": {"candidate": 3, "champion": 1}}
    ok, reasons = accept_rule(_cand(check_pass_rate=0.82, check_noise=noisy), CHAMP, spec(), veto=False)
    assert ok  # 0.9 - 0.0984 = 0.8016 <= 0.82
    line = next(r for r in reasons if "check_pass_rate" in r)
    assert "sampling-noise standard error, 3 vs 1 answers per item" in line and "0.802" in line
    ok, reasons = accept_rule(_cand(check_pass_rate=0.80, check_noise=noisy), CHAMP, spec(), veto=False)
    assert not ok  # a drop beyond the noise still fails
    quiet = {"n": 40, "se": 0.0, "margin": defaults.CHECK_PASS_TOLERANCE, "answers": {"candidate": 3, "champion": 3}}
    ok, reasons = accept_rule(_cand(check_pass_rate=0.87, check_noise=quiet), CHAMP, spec(), veto=False)
    assert not ok and any(f"- {defaults.CHECK_PASS_TOLERANCE})" in r for r in reasons)


def test_item_scores_and_aggregate_use_sampled_fractions():
    outs = [{"id": "a", "source": "real", "checks": {"x": True, "y": True}, "check_pass": True, "check_score": 1.0,
             "check_pass_frac": 0.6667, "checks_frac": {"x": 1.0, "y": 0.6667}, "check_score_mean": 0.8333},
            {"id": "b", "source": "real", "checks": {"x": False, "y": True}, "check_pass": False, "check_score": 0.5}]
    items = item_scores(outs, {}, {}, AXES)
    assert items[0]["check_pass_frac"] == pytest.approx(0.6667) and items[1]["check_pass_frac"] == 0.0
    assert items[0]["check_score"] == pytest.approx(0.8333)  # the mean over answers feeds the item score
    agg = aggregate(items, {}, AXES)
    assert agg["check_pass_rate"] == pytest.approx(0.3333, abs=1e-4)
    assert agg["by_check"] == {"x": 0.5, "y": pytest.approx(0.8333, abs=1e-4)}


def test_accept_rule_score_margin_without_pairwise():
    ok, reasons = accept_rule(_cand(win_rate=None, score=0.63), CHAMP, spec(), veto=False)
    assert ok and any("score" in r and "no pairwise" in r for r in reasons)
    ok, _ = accept_rule(_cand(win_rate=None, score=0.62), CHAMP, spec(), veto=False)
    assert not ok
    ok, reasons = accept_rule(_cand(win_rate=None, score=None), CHAMP, spec(), veto=False)
    assert not ok and any("judge the round" in r for r in reasons)


def test_accept_rule_without_champion_and_without_checks():
    ok, _ = accept_rule(_cand(), None, spec(), veto=False)
    assert ok
    ok, reasons = accept_rule(_cand(check_pass_rate=None), {"check_pass_rate": None, "score": 0.5}, spec(), False)
    assert ok and any("no deterministic checks" in r for r in reasons)


def test_compute_metrics_reads_round_files(tmp_path):
    _, pp, _ = make_project(tmp_path)
    write_outputs(pp, 0, [out_row(0), out_row(1, passed=(True, False))], tps=None)
    write_judgments(pp, 0, [judgment(0, 5, 5), judgment(1, 3, 1)])
    write_jsonl(pp.round_dir(0) / "ratings.jsonl", [{"id": "g001", "rating": 4, "comment": "", "correction": ""}])
    write_json(pp.round_dir(0) / "export.json", {"chosen_quant": "Q4_K_M", "candidates": [
        {"quant": "Q8_0", "tokens_per_sec": 9.0}, {"quant": "Q4_K_M", "tokens_per_sec": 22.5}]})
    write_json(pp.round_dir(0) / "telemetry.json", {"peak_vram_mb": 3000, "vram_total_mb": 4096, "oom_retries": 0})
    m = compute_metrics(pp, spec(), 0)
    assert m["round"] == 0 and m["n"] == 2
    assert m["tokens_per_sec"] == 22.5  # export benchmark when eval summary has none
    assert m["chosen_quant"] == "Q4_K_M" and m["peak_vram_mb"] == 3000
    assert m["quality"] == pytest.approx((1.0 + 0.75) / 2)
    assert set(m["by_criterion"]) == {"AC-001", "AC-002", "AC-003", "AC-004"}
    for key in ("check_pass_rate", "quality", "score", "by_source", "by_rubric", "by_check", "by_criterion",
                "win_rate", "tokens_per_sec", "chosen_quant", "peak_vram_mb", "judge_user_agreement"):
        assert key in m


def test_compute_metrics_prefers_eval_speed_then_output_mean(tmp_path):
    _, pp, _ = make_project(tmp_path)
    write_outputs(pp, 0, [out_row(0, tps=10.0), out_row(1, tps=20.0)], tps=18.0)
    assert compute_metrics(pp, spec(), 0)["tokens_per_sec"] == 18.0
    write_outputs(pp, 0, [out_row(0, tps=10.0), out_row(1, tps=20.0)], tps=None)
    assert compute_metrics(pp, spec(), 0)["tokens_per_sec"] == 15.0


def test_compute_metrics_without_eval_raises(tmp_path):
    _, pp, _ = make_project(tmp_path)
    with pytest.raises(FtmError) as e:
        compute_metrics(pp, spec(), 0)
    assert e.value.code == "NO_EVAL" and "ftm eval" in e.value.hint


def test_criteria_with_real_spec_dataclass():
    from ftm.spec import SPEC_TEMPLATE, parse_spec_text
    s = parse_spec_text(SPEC_TEMPLATE)
    m = {"score": 0.9, "by_rubric": {"accuracy": {"mean": 4.0, "norm": 0.75}},
         "by_check": {"json_schema": 1.0, "owners": 0.5}}
    st = criteria_status(m, s)
    assert len(st) == 4 and all(v["value"] is not None for v in st.values())
    by_metric = {v["metric"]: v["met"] for v in st.values()}
    assert by_metric["check:json_schema"] is True and by_metric["check:owners"] is False
    assert by_metric["rubric:accuracy"] is True and by_metric["score"] is True
    assert [a["id"] for a in rubric_axes(s)] == ["accuracy", "style"]
