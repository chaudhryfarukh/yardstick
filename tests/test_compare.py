import numpy as np
import pytest

from tests.factories import make_run
from yardstick.compare import compare_runs
from yardstick.errors import RunFileError
from yardstick.scorers import ScoreResult


def scores(rng, n, base_level=0.8, noise=0.05):
    return {f"case-{i:02}": [float(np.clip(base_level + rng.normal(0, noise), 0, 1))]
            for i in range(n)}  # fmt: skip


def test_clear_regression_is_flagged_with_the_cases_that_broke():
    rng = np.random.default_rng(0)
    base = scores(rng, 30)
    cand = {case: [0.2] if i < 12 else values for i, (case, values) in enumerate(base.items())}
    result = compare_runs(make_run({"m": base}), make_run({"m": cand}), resamples=2_000)
    assert result.regressed
    score, passes = result.metrics
    assert score.metric == "score"
    assert score.diff < 0
    assert score.high < 0
    assert passes.newly_failing == [f"case-{i:02}" for i in range(12)]
    assert passes.p_value == pytest.approx(2 / 2**12)
    assert all(m.p_adjusted >= m.p_value for m in result.metrics)


def test_identical_runs_are_not_a_regression():
    run = make_run({"m": scores(np.random.default_rng(1), 25)})
    result = compare_runs(run, run, resamples=2_000)
    assert not result.regressed
    assert all(m.p_value == 1.0 for m in result.metrics)


def test_noise_alone_is_not_significant():
    rng = np.random.default_rng(2)
    base = scores(rng, 40)
    cand = {c: [float(np.clip(v[0] + rng.normal(0, 0.03), 0, 1))] for c, v in base.items()}
    result = compare_runs(make_run({"m": base}), make_run({"m": cand}), resamples=2_000)
    assert not result.regressed
    assert not any(m.improvement for m in result.metrics)


def test_improvement_is_reported_but_does_not_fail():
    rng = np.random.default_rng(3)
    cand = scores(rng, 30)
    base = {case: [0.1] if i < 12 else v for i, (case, v) in enumerate(cand.items())}
    result = compare_runs(make_run({"m": base}), make_run({"m": cand}), resamples=2_000)
    assert not result.regressed
    assert all(m.improvement for m in result.metrics)


def test_min_effect_ignores_significant_but_tiny_drops():
    base = {f"c{i}": [0.90] for i in range(40)}
    cand = {f"c{i}": [0.88] for i in range(40)}
    strict = compare_runs(make_run({"m": base}), make_run({"m": cand}), resamples=2_000)
    assert strict.regressed  # a consistent 0.02 drop on every case is real...
    lenient = compare_runs(
        make_run({"m": base}), make_run({"m": cand}), min_effect=0.05, resamples=2_000
    )
    assert not lenient.regressed  # ...but smaller than what we said we care about


def test_repeats_are_averaged_and_majority_voted_per_case():
    base = {"a": [1.0, 1.0, 1.0], "b": [1.0, 1.0, 0.0]}
    cand = {"a": [1.0, 0.0, 0.0], "b": [1.0, 1.0, 1.0]}
    result = compare_runs(make_run({"m": base}), make_run({"m": cand}), resamples=2_000)
    passes = next(m for m in result.metrics if m.metric == "pass_rate")
    assert passes.newly_failing == ["a"]
    assert passes.newly_passing == []
    assert any("only 2 paired cases" in w for w in result.warnings)


def _with_scorers(run, values):
    """Give every sample two scorers, `format` and `judge`, with per-case values."""
    for sample in run.samples:
        fmt, judge = values[sample.case]
        sample.scores = [
            ScoreResult(scorer="format", value=fmt, passed=fmt >= 0.5),
            ScoreResult(scorer="judge", value=judge, passed=judge >= 0.5),
        ]
        sample.score = (fmt + judge) / 2
        sample.passed = fmt >= 0.5 and judge >= 0.5
    return run


def test_case_changes_explain_the_regression_worst_first():
    base = _with_scorers(
        make_run({"m": {"same": [1.0], "small": [1.0], "big": [1.0], "up": [0.0]}}),
        {"same": (1.0, 1.0), "small": (1.0, 0.8), "big": (1.0, 1.0), "up": (0.0, 1.0)},
    )
    cand = _with_scorers(
        make_run({"m": {"same": [1.0], "small": [1.0], "big": [1.0], "up": [1.0]}}),
        {"same": (1.0, 1.0), "small": (1.0, 0.6), "big": (0.0, 0.9), "up": (1.0, 1.0)},
    )
    result = compare_runs(base, cand, resamples=500)
    assert [c.case for c in result.changes] == ["big", "small", "up"]  # "same" did not move
    big, small, up = result.changes
    assert big.delta == pytest.approx(-0.55)
    assert big.flip == "newly failing"
    assert big.scorers == pytest.approx({"format": -1.0, "judge": -0.1})
    assert list(big.scorers) == ["format", "judge"]
    assert small.flip is None
    assert small.candidate_passed
    assert up.flip == "newly passing"
    assert [c.case for c in result.drops("m")] == ["big", "small"]


def test_flips_on_flaky_cases_are_marked():
    base = make_run({"m": {"a": [1.0, 1.0, 0.0], "b": [1.0, 1.0, 1.0]}})
    cand = make_run({"m": {"a": [1.0, 0.0, 0.0], "b": [0.0, 0.0, 0.0]}})
    result = compare_runs(base, cand, resamples=500)
    flaky = {c.case: c.flaky for c in result.changes}
    assert flaky == {"a": True, "b": False}


def test_only_shared_models_and_cases_are_compared():
    base = make_run({"m": {"x": [1.0], "y": [1.0]}, "old": {"x": [1.0]}})
    cand = make_run({"m": {"x": [1.0], "z": [0.0]}, "new": {"x": [0.0]}})
    result = compare_runs(base, cand, resamples=2_000)
    assert {m.model for m in result.metrics} == {"m"}
    assert all(m.n == 1 for m in result.metrics)
    assert any("2 cases were scored in only one run" in w for w in result.warnings)


def test_model_filter_and_errors():
    run = make_run({"m": {"x": [1.0]}})
    with pytest.raises(RunFileError, match="no model id in common"):
        compare_runs(run, make_run({"other": {"x": [1.0]}}))
    with pytest.raises(RunFileError, match="not in both runs"):
        compare_runs(run, run, models=["ghost"])


def test_interval_method_defaults_to_the_candidate_run_and_can_be_overridden():
    rng = np.random.default_rng(4)
    base = make_run({"m": scores(rng, 12)})
    cand = make_run({"m": scores(rng, 12)})
    cand.interval = "bca"
    assert compare_runs(base, cand, resamples=500).interval == "bca"
    overridden = compare_runs(base, cand, interval="t", resamples=500)
    assert overridden.interval == "t"
    # Only the interval changes; the tests behind the verdict are the same.
    default = compare_runs(base, cand, resamples=500)
    assert [m.p_value for m in overridden.metrics] == [m.p_value for m in default.metrics]
    assert [m.low for m in overridden.metrics] != [m.low for m in default.metrics]


def test_simulated_runs_are_called_out():
    run = make_run({"m": {"x": [1.0]}}, provider="fake")
    assert any("fake provider" in w for w in compare_runs(run, run, resamples=2_000).warnings)
