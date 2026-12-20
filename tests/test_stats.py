import numpy as np
import pytest

from yardstick import stats


def _coverage(method, n, trials, rng, resamples=2_000):
    # Beta(4, 1.5) is skewed towards 1 and bounded, like real per-case scores.
    true_mean = 4 / 5.5
    covered = 0
    for _ in range(trials):
        sample = rng.beta(4, 1.5, size=n)
        ci = stats.mean_interval(sample, method=method, resamples=resamples, seed=rng)
        covered += ci.low <= true_mean <= ci.high
    return covered / trials


def test_bca_covers_the_true_mean_at_nominal_rate():
    assert 0.915 <= _coverage("bca", 40, 800, np.random.default_rng(1)) <= 0.975


def test_small_suites_get_an_interval_that_covers():
    # The percentile bootstrap covers about 88% at 10 cases (scripts/calibration.py);
    # the t interval that `auto` picks there gets close to the nominal 95%.
    rng = np.random.default_rng(6)
    assert _coverage("percentile", 10, 600, rng) < 0.91
    assert _coverage("auto", 10, 600, rng) >= 0.92


def test_auto_picks_t_for_small_suites_and_bca_from_30_cases():
    rng = np.random.default_rng(7)
    assert stats.mean_interval(rng.random(29), seed=0).method == "t"
    assert stats.mean_interval(rng.random(30), seed=0).method == "bca"
    assert stats.mean_interval(rng.random(5), method="percentile", seed=0).method == "percentile"


def test_t_interval_matches_the_textbook_formula():
    values = [0.2, 0.4, 0.4, 0.6, 0.9]
    ci = stats.mean_interval(values, method="t")
    mean = sum(values) / 5
    sd = float(np.std(values, ddof=1))
    half = 2.7764451051977987 * sd / 5**0.5  # t(0.975, df=4)
    assert ci.estimate == pytest.approx(mean)
    assert (ci.low, ci.high) == pytest.approx((mean - half, mean + half))


def test_bca_matches_scipy():
    # Cross-checked against scipy.stats.bootstrap(method="BCa", n_resamples=200_000):
    # (0.62048, 0.81385). The tolerance covers Monte Carlo error at 50,000 resamples.
    values = [0.845, 0.979, 0.611, 0.898, 0.648, 0.666, 0.412, 0.878, 0.816, 0.541, 0.849,
              0.519]  # fmt: skip
    ci = stats.mean_interval(values, method="bca", resamples=50_000, seed=0)
    assert ci.low == pytest.approx(0.62048, abs=0.004)
    assert ci.high == pytest.approx(0.81385, abs=0.004)


@pytest.mark.parametrize(
    ("p", "df", "expected"),
    [
        (0.975, 1, 12.706204736174698),
        (0.975, 4, 2.7764451051977987),
        (0.975, 9, 2.2621571627982053),
        (0.975, 29, 2.045229642132703),
        (0.995, 2, 9.924843200918275),
        (0.9, 1000, 1.2823987035220476),
        (0.025, 9, -2.2621571627982053),
    ],
)
def test_student_t_quantile(p, df, expected):
    # Reference values from scipy.stats.t.ppf.
    assert stats.student_t_quantile(p, df) == pytest.approx(expected, rel=1e-7)


def test_student_t_quantile_rejects_bad_input():
    with pytest.raises(ValueError, match="between 0 and 1"):
        stats.student_t_quantile(1.0, 5)
    with pytest.raises(ValueError, match="df"):
        stats.student_t_quantile(0.9, 0)


def test_intervals_stay_inside_the_bounds():
    values = [1.0, 1.0, 1.0, 0.9, 1.0]
    ci = stats.mean_interval(values, method="t", bounds=(0.0, 1.0))
    assert ci.high == 1.0
    assert ci.low < ci.estimate
    single = stats.mean_interval([0.7], bounds=(0.0, 1.0))
    assert (single.low, single.high) == (0.0, 1.0)  # one case says nothing about spread
    same = stats.mean_interval([0.5] * 8, method="bca", seed=0)
    assert (same.low, same.high) == (0.5, 0.5)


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


def test_mean_interval_rejects_empty_and_nan():
    with pytest.raises(ValueError, match="non-empty"):
        stats.mean_interval([])
    with pytest.raises(ValueError, match="finite"):
        stats.mean_interval([0.5, float("nan")])


@pytest.mark.parametrize("method", ["bca", "percentile"])
def test_bootstrap_is_reproducible_with_a_seed(method):
    values = [0.1, 0.9, 0.4, 0.7, 0.3]
    first = stats.mean_interval(values, method=method, seed=7)
    assert first == stats.mean_interval(values, method=method, seed=7)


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
    # The effect is about 3.3 standard errors, so the power is about 0.91; the bound
    # leaves room for simulation noise at 300 trials.
    rng = np.random.default_rng(4)
    trials = 300
    detected = 0
    for _ in range(trials):
        base, cand = _paired_runs(rng, 40, shift=-0.06)
        result = stats.paired_difference(base, cand, resamples=2_000, seed=rng)
        detected += result.p_value < 0.05 and result.high < 0
    assert detected / trials >= 0.85


def test_pairing_is_what_gives_the_power():
    # The same shift is invisible to an unpaired interval because case difficulty
    # swamps it, but obvious once each case is compared with itself.
    rng = np.random.default_rng(5)
    base, cand = _paired_runs(rng, 40, shift=-0.06)
    paired = stats.paired_difference(base, cand, seed=1)
    unpaired_base = stats.mean_interval(base, seed=1)
    unpaired_cand = stats.mean_interval(cand, seed=1)
    assert paired.high < 0
    assert unpaired_cand.high > unpaired_base.low  # intervals overlap


def test_paired_difference_of_identical_runs():
    values = [0.2, 0.5, 0.9]
    result = stats.paired_difference(values, values, seed=0)
    assert result.diff == 0
    assert result.p_value == 1.0


def test_paired_p_value_does_not_depend_on_the_interval_method():
    rng = np.random.default_rng(8)
    base, cand = _paired_runs(rng, 20, shift=-0.03)
    t = stats.paired_difference(base, cand, method="t", seed=3)
    bca = stats.paired_difference(base, cand, method="bca", seed=3)
    assert t.p_value == bca.p_value
    assert (t.method, bca.method) == ("t", "bca")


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
