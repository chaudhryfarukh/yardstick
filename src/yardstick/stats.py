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

import numpy as np
import numpy.typing as npt

DEFAULT_RESAMPLES = 10_000
# Bootstrap resamples are drawn in blocks so a 5,000-case suite does not allocate a
# 10,000 x 5,000 matrix in one go.
_BLOCK = 1_000

Seed = int | np.random.Generator | None
FloatArray = npt.NDArray[np.float64]
Values = Sequence[float] | FloatArray


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float


@dataclass(frozen=True)
class PairedDifference:
    n: int
    base_mean: float
    candidate_mean: float
    diff: float
    low: float
    high: float
    p_value: float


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


def bootstrap_mean_ci(
    values: Values,
    *,
    confidence: float = 0.95,
    resamples: int = DEFAULT_RESAMPLES,
    seed: Seed = None,
) -> Interval:
    """Percentile bootstrap interval for the mean."""
    data = _as_array(values)
    means = _bootstrap_means(data, resamples, _rng(seed))
    tail = (1 - confidence) / 2
    low, high = np.quantile(means, [tail, 1 - tail])
    return Interval(float(data.mean()), float(low), float(high))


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
    return Interval(p, low, high)


def paired_difference(
    base: Values,
    candidate: Values,
    *,
    confidence: float = 0.95,
    resamples: int = DEFAULT_RESAMPLES,
    seed: Seed = None,
) -> PairedDifference:
    """Mean of candidate - base over matched cases, with a CI and a two-sided p-value.

    The interval is a paired bootstrap. The p-value comes from a sign-flip randomisation
    test: under the null hypothesis that the two runs are exchangeable, each per-case
    difference is equally likely to have either sign. That test holds its false-positive
    rate at small n better than a shifted bootstrap does.
    """
    b = _as_array(base)
    c = _as_array(candidate)
    if b.size != c.size:
        raise ValueError("base and candidate must have the same length")
    rng = _rng(seed)
    d = c - b
    observed = float(d.mean())

    means = _bootstrap_means(d, resamples, rng)
    tail = (1 - confidence) / 2
    low, high = np.quantile(means, [tail, 1 - tail])

    extreme = 0
    for start in range(0, resamples, _BLOCK):
        stop = min(start + _BLOCK, resamples)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(stop - start, d.size))
        flipped = np.abs((signs * d).mean(axis=1))
        # The tolerance stops float noise from deciding ties with the observed value.
        extreme += int(np.count_nonzero(flipped >= abs(observed) - 1e-12))
    p_value = (extreme + 1) / (resamples + 1)

    return PairedDifference(
        n=int(d.size),
        base_mean=float(b.mean()),
        candidate_mean=float(c.mean()),
        diff=observed,
        low=float(low),
        high=float(high),
        p_value=min(1.0, p_value),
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
