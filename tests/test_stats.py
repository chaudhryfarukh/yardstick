import numpy as np
import pytest

from yardstick import stats


def test_bootstrap_ci_covers_true_mean_at_nominal_rate():
    # Beta(2, 5) is skewed and bounded like real per-case scores. With 40 cases the
    # percentile bootstrap should cover the true mean close to 95% of the time; it is
    # known to under-cover slightly at small n, hence the asymmetric tolerance.
    rng = np.random.default_rng(1)
    true_mean = 2 / 7
    trials = 400
    covered = 0
    for _ in range(trials):
        sample = rng.beta(2, 5, size=40)
        ci = stats.bootstrap_mean_ci(sample, resamples=2_000, seed=rng)
        covered += ci.low <= true_mean <= ci.high
    assert 0.91 <= covered / trials <= 0.98


def test_wilson_covers_true_proportion_at_nominal_rate():
    rng = np.random.default_rng(2)
    p, n, trials = 0.85, 30, 2_000
    covered = 0
    for _ in range(trials):
        k = int(rng.binomial(n, p))
        ci = stats.wilson_interval(k, n)
        covered += ci.low <= p <= ci.high
    assert 0.92 <= covered / trials <= 0.99


def test_wilson_stays_open_at_the_extremes():
    ci = stats.wilson_interval(20, 20)
    assert ci.estimate == 1.0
    assert ci.high == pytest.approx(1.0)
    assert 0.80 < ci.low < 0.90  # 20/20 is not proof of a 100% pass rate

    assert stats.wilson_interval(0, 20).low == 0.0


def test_bootstrap_rejects_empty_and_nan():
    with pytest.raises(ValueError, match="non-empty"):
        stats.bootstrap_mean_ci([])
    with pytest.raises(ValueError, match="finite"):
        stats.bootstrap_mean_ci([0.5, float("nan")])


def test_bootstrap_is_reproducible_with_a_seed():
    values = [0.1, 0.9, 0.4, 0.7, 0.3]
    assert stats.bootstrap_mean_ci(values, seed=7) == stats.bootstrap_mean_ci(values, seed=7)


def _paired_runs(rng, n, shift):
    # Cases differ a lot in difficulty; the runs differ only by `shift` plus noise.
    # This is the situation pairing exists for.
    difficulty = rng.uniform(0.2, 0.9, size=n)
    base = np.clip(difficulty + rng.normal(0, 0.08, size=n), 0, 1)
    cand = np.clip(difficulty + shift + rng.normal(0, 0.08, size=n), 0, 1)
    return base, cand


def test_paired_test_holds_false_positive_rate_under_the_null():
    rng = np.random.default_rng(3)
    trials = 300
    false_positives = 0
    for _ in range(trials):
        base, cand = _paired_runs(rng, 30, shift=0.0)
        result = stats.paired_difference(base, cand, resamples=2_000, seed=rng)
        false_positives += result.p_value < 0.05
    assert false_positives / trials <= 0.08


def test_paired_test_detects_a_real_regression():
    rng = np.random.default_rng(4)
    trials = 100
    detected = 0
    for _ in range(trials):
        base, cand = _paired_runs(rng, 40, shift=-0.06)
        result = stats.paired_difference(base, cand, resamples=2_000, seed=rng)
        detected += result.p_value < 0.05 and result.high < 0
    assert detected / trials >= 0.9


def test_pairing_is_what_gives_the_power():
    # The same shift is invisible to an unpaired interval because case difficulty
    # swamps it, but obvious once each case is compared with itself.
    rng = np.random.default_rng(5)
    base, cand = _paired_runs(rng, 40, shift=-0.06)
    paired = stats.paired_difference(base, cand, seed=1)
    unpaired_base = stats.bootstrap_mean_ci(base, seed=1)
    unpaired_cand = stats.bootstrap_mean_ci(cand, seed=1)
    assert paired.high < 0
    assert unpaired_cand.high > unpaired_base.low  # intervals overlap


def test_paired_difference_of_identical_runs():
    values = [0.2, 0.5, 0.9]
    result = stats.paired_difference(values, values, seed=0)
    assert result.diff == 0
    assert result.p_value == 1.0


def test_paired_difference_requires_equal_lengths():
    with pytest.raises(ValueError, match="same length"):
        stats.paired_difference([1.0, 0.0], [1.0])


def test_mcnemar_matches_hand_computed_value():
    # n = 12 discordant pairs, k = 2: 2 * (C(12,0) + C(12,1) + C(12,2)) / 2**12
    assert stats.mcnemar_exact(10, 2) == pytest.approx(2 * 79 / 4096)
    assert stats.mcnemar_exact(2, 10) == stats.mcnemar_exact(10, 2)


def test_mcnemar_edge_cases():
    assert stats.mcnemar_exact(0, 0) == 1.0
    assert stats.mcnemar_exact(5, 5) == 1.0
    assert stats.mcnemar_exact(0, 6) == pytest.approx(2 / 64)
    assert 0 < stats.mcnemar_exact(0, 2_000) < 1e-300 or stats.mcnemar_exact(0, 2_000) == 0.0


def test_holm_adjustment():
    assert stats.holm_adjust([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert stats.holm_adjust([0.5, 0.9]) == pytest.approx([1.0, 1.0])
    assert stats.holm_adjust([]) == []


def test_percentiles():
    latencies = [0.1 * i for i in range(1, 101)]
    assert stats.percentile(latencies, 50) == pytest.approx(5.05)
    assert stats.percentile(latencies, 95) == pytest.approx(9.505)


def test_krippendorff_alpha():
    assert stats.krippendorff_alpha_interval([[3, 3], [5, 5], [1, 1]]) == 1.0
    # Cross-checked against the `krippendorff` package (interval metric).
    units = [[4, 4, 5], [2, 3, 2], [5, 5, 5], [1, 2, 1], [3, 3, 4], [4, 4]]
    assert stats.krippendorff_alpha_interval(units) == pytest.approx(0.8740157480314961)


def test_krippendorff_alpha_undefined_cases():
    assert stats.krippendorff_alpha_interval([[4], [3]]) is None
    assert stats.krippendorff_alpha_interval([[4, 4], [4, 4]]) is None
