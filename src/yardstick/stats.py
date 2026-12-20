"""Statistics for summaries and run comparisons.

Every function takes one value per *case*. When a suite runs each case several times,
the repeats are averaged before they reach this module: repeats of one case are not
independent draws from the population of tasks, and treating them as such would make
every interval look narrower than it is.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist
from typing import Literal

import numpy as np
import numpy.typing as npt

DEFAULT_RESAMPLES = 10_000
# Below this many cases `auto` uses the t interval, from it on BCa. The percentile and
# BCa bootstraps are too narrow on small samples: the bootstrap distribution of the mean
# has the plug-in variance (divisor n, not n - 1) and ignores the uncertainty in the
# standard error itself, which is what the t quantile pays for. scripts/calibration.py
# measures the coverage of each method at 10, 30 and 100 cases.
SMALL_SAMPLE = 30
# Bootstrap resamples are drawn in blocks so a 5,000-case suite does not allocate a
# 10,000 x 5,000 matrix in one go.
_BLOCK = 1_000

Seed = int | np.random.Generator | None
FloatArray = npt.NDArray[np.float64]
Values = Sequence[float] | FloatArray
IntervalMethod = Literal["auto", "t", "bca", "percentile"]
Bounds = tuple[float, float] | None

_NORMAL = NormalDist()


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float
    method: str = ""


@dataclass(frozen=True)
class PairedDifference:
    n: int
    base_mean: float
    candidate_mean: float
    diff: float
    low: float
    high: float
    p_value: float
    method: str = ""


def _rng(seed: Seed) -> np.random.Generator:
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(seed)


def _as_array(values: Values) -> FloatArray:
    data = np.asarray(values, dtype=float)
    if data.ndim != 1 or data.size == 0:
        raise ValueError("expected a non-empty sequence of numbers")
    if not np.all(np.isfinite(data)):
        raise ValueError("values must be finite")
    return data


def _bootstrap_means(data: FloatArray, resamples: int, rng: np.random.Generator) -> FloatArray:
    out = np.empty(resamples)
    for start in range(0, resamples, _BLOCK):
        stop = min(start + _BLOCK, resamples)
        idx = rng.integers(0, data.size, size=(stop - start, data.size))
        out[start:stop] = data[idx].mean(axis=1)
    return out


def _incomplete_beta(x: float, a: float, b: float) -> float:
    """Regularised incomplete beta I_x(a, b), by Lentz's continued fraction."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    # The fraction converges quickly only below the mean of Beta(a, b); use the symmetry
    # I_x(a, b) = 1 - I_{1-x}(b, a) above it.
    if x > (a + 1) / (a + b + 2):
        return 1.0 - _incomplete_beta(1.0 - x, b, a)
    log_front = (
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log1p(-x)
    )  # fmt: skip
    tiny = 1e-300
    c, d = 1.0, 1.0 - (a + b) * x / (a + 1)
    d = 1.0 / (d if abs(d) > tiny else tiny)
    result = d
    for m in range(1, 300):
        for numerator in (
            m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
            -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1)),
        ):
            d = 1.0 + numerator * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + numerator / c
            c = c if abs(c) > tiny else tiny
            result *= c * d
        if abs(c * d - 1.0) < 1e-15:
            break
    return math.exp(log_front) * result / a


def student_t_cdf(t: float, df: float) -> float:
    tail = 0.5 * _incomplete_beta(df / (df + t * t), df / 2, 0.5)
    return 1.0 - tail if t > 0 else tail


def student_t_quantile(p: float, df: float) -> float:
    """Inverse CDF of Student's t, by bisection on the CDF.

    numpy has no t distribution and scipy is a large dependency for one function.
    Bisection is slow by numerical standards and still takes microseconds here.
    """
    if not 0 < p < 1:
        raise ValueError("p must be between 0 and 1")
    if df <= 0:
        raise ValueError("df must be positive")
    if p == 0.5:
        return 0.0
    if p < 0.5:
        return -student_t_quantile(1 - p, df)
    low, high = 0.0, 1.0
    while student_t_cdf(high, df) < p:
        low, high = high, high * 2
    for _ in range(100):
        mid = (low + high) / 2
        if student_t_cdf(mid, df) < p:
            low = mid
        else:
            high = mid
        if high - low < 1e-12 * max(1.0, high):
            break
    return (low + high) / 2


def resolve_method(method: IntervalMethod, n: int) -> IntervalMethod:
    if method == "auto":
        return "t" if n < SMALL_SAMPLE else "bca"
    return method


def _t_interval(data: FloatArray, confidence: float) -> tuple[float, float]:
    mean = float(data.mean())
    se = float(data.std(ddof=1)) / math.sqrt(data.size)
    half = student_t_quantile(1 - (1 - confidence) / 2, data.size - 1) * se
    return mean - half, mean + half


def _bca_interval(
    data: FloatArray, confidence: float, resamples: int, rng: np.random.Generator
) -> tuple[float, float]:
    means = _bootstrap_means(data, resamples, rng)
    mean = float(data.mean())
    # Bias correction: where the observed mean sits in its own bootstrap distribution.
    # Ties are common (scores of 0 and 1), so they count as half below, half above.
    below = np.count_nonzero(means < mean) + 0.5 * np.count_nonzero(means == mean)
    share = min(max(below / resamples, 0.5 / resamples), 1 - 0.5 / resamples)
    z0 = _NORMAL.inv_cdf(share)
    # Acceleration from the jackknife. For the mean the leave-one-out deviations are
    # proportional to the residuals, so this is the sample skewness over 6 sqrt(n).
    resid = data - mean
    spread = float((resid**2).sum())
    accel = float((resid**3).sum()) / (6 * spread**1.5) if spread > 0 else 0.0
    tail = (1 - confidence) / 2
    levels = []
    for z in (_NORMAL.inv_cdf(tail), _NORMAL.inv_cdf(1 - tail)):
        shifted = z0 + z
        levels.append(_NORMAL.cdf(z0 + shifted / (1 - accel * shifted)))
    low, high = np.quantile(means, levels)
    return float(low), float(high)


def mean_interval(
    values: Values,
    *,
    method: IntervalMethod = "auto",
    confidence: float = 0.95,
    resamples: int = DEFAULT_RESAMPLES,
    seed: Seed = None,
    bounds: Bounds = None,
) -> Interval:
    """Confidence interval for the mean of one value per case.

    `t` is Student's t interval, `bca` the bias-corrected and accelerated bootstrap,
    `percentile` the plain percentile bootstrap, and `auto` picks t below SMALL_SAMPLE
    cases and BCa from there on. `bounds` is the range the values can take; endpoints
    are clipped to it, and a single case gets the whole range, since one value says
    nothing about the spread.
    """
    data = _as_array(values)
    mean = float(data.mean())
    chosen = resolve_method(method, data.size)
    if data.size == 1:
        low, high = bounds if bounds is not None else (mean, mean)
        return Interval(mean, low, high, chosen)
    if np.all(data == data[0]):
        # No spread to resample or to estimate a standard error from.
        return Interval(mean, mean, mean, chosen)
    match chosen:
        case "t":
            low, high = _t_interval(data, confidence)
        case "bca":
            low, high = _bca_interval(data, confidence, resamples, _rng(seed))
        case "percentile":
            tail = (1 - confidence) / 2
            means = _bootstrap_means(data, resamples, _rng(seed))
            low, high = (float(q) for q in np.quantile(means, [tail, 1 - tail]))
        case _:
            raise ValueError(f"unknown interval method {method!r}")
    if bounds is not None:
        low, high = max(low, bounds[0]), min(high, bounds[1])
    return Interval(mean, low, high, chosen)


def wilson_interval(successes: int, n: int, *, confidence: float = 0.95) -> Interval:
    """Wilson score interval for a binomial proportion.

    Used for pass rates instead of the bootstrap: when every case passes, the bootstrap
    collapses to [1, 1], which reads as certainty. Wilson stays honest at 0% and 100%.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= successes <= n:
        raise ValueError("successes must be between 0 and n")
    z = NormalDist().inv_cdf(1 - (1 - confidence) / 2)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    low = 0.0 if successes == 0 else max(0.0, centre - half)
    high = 1.0 if successes == n else min(1.0, centre + half)
    return Interval(p, low, high, "wilson")


def paired_difference(
    base: Values,
    candidate: Values,
    *,
    method: IntervalMethod = "auto",
    confidence: float = 0.95,
    resamples: int = DEFAULT_RESAMPLES,
    seed: Seed = None,
    bounds: Bounds = None,
) -> PairedDifference:
    """Mean of candidate - base over matched cases, with a CI and a two-sided p-value.

    The interval is `mean_interval` over the per-case differences. The p-value comes
    from a sign-flip randomisation test: under the null hypothesis that the two runs are
    exchangeable, each per-case difference is equally likely to have either sign. That
    test holds its false-positive rate at small n better than a shifted bootstrap does.
    """
    b = _as_array(base)
    c = _as_array(candidate)
    if b.size != c.size:
        raise ValueError("base and candidate must have the same length")
    # Separate streams, so the p-value does not depend on which interval was asked for.
    interval_rng, test_rng = _rng(seed).spawn(2)
    d = c - b
    observed = float(d.mean())
    interval = mean_interval(
        d, method=method, confidence=confidence, resamples=resamples, seed=interval_rng,
        bounds=bounds,
    )  # fmt: skip

    extreme = 0
    for start in range(0, resamples, _BLOCK):
        stop = min(start + _BLOCK, resamples)
        signs = test_rng.choice(np.array([-1.0, 1.0]), size=(stop - start, d.size))
        flipped = np.abs((signs * d).mean(axis=1))
        # The tolerance stops float noise from deciding ties with the observed value.
        extreme += int(np.count_nonzero(flipped >= abs(observed) - 1e-12))
    p_value = (extreme + 1) / (resamples + 1)

    return PairedDifference(
        n=int(d.size),
        base_mean=float(b.mean()),
        candidate_mean=float(c.mean()),
        diff=observed,
        low=interval.low,
        high=interval.high,
        p_value=min(1.0, p_value),
        method=interval.method,
    )


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar test.

    `b` and `c` are the discordant counts (passed only in base, passed only in candidate).
    Concordant pairs carry no information about which run is better, so they don't appear.
    """
    if b < 0 or c < 0:
        raise ValueError("counts must be non-negative")
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, in the input order."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted


def percentile(values: Values, q: float) -> float:
    return float(np.percentile(_as_array(values), q))


def krippendorff_alpha_interval(units: Sequence[Sequence[float]]) -> float | None:
    """Krippendorff's alpha with the interval metric.

    Each unit is one item rated several times (here: the same judge asked repeatedly).
    1.0 is perfect agreement, 0.0 is what you'd get from ratings shuffled across items,
    negative is systematic disagreement. Returns None when it is undefined: fewer than
    two ratings for every item, or no variation at all.
    """
    pairable = [np.asarray(u, dtype=float) for u in units if len(u) >= 2]
    if not pairable:
        return None
    n = sum(u.size for u in pairable)
    observed = sum(float(((u[:, None] - u[None, :]) ** 2).sum()) / (u.size - 1) for u in pairable)
    observed /= n
    pooled = np.concatenate(pairable)
    expected = float(((pooled[:, None] - pooled[None, :]) ** 2).sum()) / (n * (n - 1))
    if expected == 0:
        return None
    return 1 - observed / expected
