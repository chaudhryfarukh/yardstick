"""Check that yardstick's intervals and tests behave as advertised, by simulation.

    python scripts/calibration.py [--trials 2000]

For each method it draws many synthetic eval results where the truth is known, then
counts how often a 95% interval contains the true value (should be close to 95%) and how
often a test calls a non-existent difference significant at 0.05 (should be at most 5%).
The README quotes the output of one run of this script.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable

import numpy as np

from yardstick import stats

SIZES = (10, 30, 100)
METHODS: tuple[stats.IntervalMethod, ...] = ("percentile", "bca", "t")
# Per-case scores skewed towards 1, as eval scores usually are. Beta(4, 1.5) has mean
# 4 / 5.5. The second shape is what a pass/fail scorer gives with 3 repeats: each case
# has its own pass probability and the score is the share of repeats that passed, so
# scores are tied at 0, 1/3, 2/3 and 1.
TRUE_MEAN = 4 / 5.5
Generator = Callable[[np.random.Generator, int], np.ndarray]
SHAPES: dict[str, Generator] = {
    "continuous scores, Beta(4, 1.5)": lambda rng, n: rng.beta(4, 1.5, n),
    "pass/fail averaged over 3 repeats": lambda rng, n: rng.binomial(3, rng.beta(4, 1.5, n)) / 3,
}


def interval_coverage(
    shape: Generator, n: int, trials: int, rng: np.random.Generator
) -> dict[str, tuple[float, float, float]]:
    """Per method: coverage, how often the whole interval sits above the truth, and the
    mean width. Every method sees the same simulated suites."""
    covered = dict.fromkeys(METHODS, 0)
    above = dict.fromkeys(METHODS, 0)
    width = dict.fromkeys(METHODS, 0.0)
    for _ in range(trials):
        scores = shape(rng, n)
        for method in METHODS:
            ci = stats.mean_interval(
                scores, method=method, resamples=2000, seed=rng, bounds=(0.0, 1.0)
            )
            covered[method] += ci.low <= TRUE_MEAN <= ci.high
            above[method] += ci.low > TRUE_MEAN
            width[method] += ci.high - ci.low
    return {m: (covered[m] / trials, above[m] / trials, width[m] / trials) for m in METHODS}


def wilson_coverage(n: int, p: float, trials: int, rng: np.random.Generator) -> float:
    covered = 0
    for _ in range(trials):
        ci = stats.wilson_interval(int(rng.binomial(n, p)), n)
        covered += ci.low <= p <= ci.high
    return covered / trials


def sign_flip_false_positives(n: int, trials: int, rng: np.random.Generator) -> float:
    hits = 0
    for _ in range(trials):
        # Cases differ in difficulty; both runs see the same cases with independent noise.
        difficulty = rng.beta(4, 1.5, n)
        base = np.clip(difficulty + rng.normal(0, 0.1, n), 0, 1)
        candidate = np.clip(difficulty + rng.normal(0, 0.1, n), 0, 1)
        result = stats.paired_difference(base, candidate, resamples=2000, seed=rng)
        hits += result.p_value < 0.05
    return hits / trials


def mcnemar_false_positives(n: int, trials: int, rng: np.random.Generator) -> float:
    hits = 0
    for _ in range(trials):
        pass_prob = rng.beta(4, 1.5, n)
        base = rng.random(n) < pass_prob
        candidate = rng.random(n) < pass_prob
        failing = int(np.sum(base & ~candidate))
        passing = int(np.sum(candidate & ~base))
        hits += stats.mcnemar_exact(failing, passing) < 0.05
    return hits / trials


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trials", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261220)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    t = args.trials

    print(f"{t} simulated suites per cell, seed {args.seed}")
    print("Cells: coverage (target 0.95), share of intervals entirely above the true mean")
    print("(an optimistic lower bound; target 0.025), mean width.")
    for name, shape in SHAPES.items():
        print(f"\n95% interval for the mean score, {name}")
        print(" " * 14 + "".join(f"{n} cases".ljust(24) for n in SIZES).rstrip())
        results = {n: interval_coverage(shape, n, t, rng) for n in SIZES}
        for method in METHODS:
            cells = ["{:.3f}  {:.3f}  {:.3f}".format(*results[n][method]) for n in SIZES]
            print(f"  {method:<12}" + "".join(c.ljust(24) for c in cells).rstrip())
        auto = [f"= {stats.resolve_method('auto', n)}" for n in SIZES]
        print(f"  {'auto':<12}" + "".join(a.ljust(24) for a in auto).rstrip())

    print("\n95% Wilson interval coverage of the pass rate, p = 0.85 (target 0.95)")
    print("  " + "  ".join(f"{n:>3} cases: {wilson_coverage(n, 0.85, t, rng):.3f}" for n in SIZES))
    print("\nfalse-positive rate at alpha 0.05, no real difference (target <= 0.05)")
    for n in SIZES:
        rate = sign_flip_false_positives(n, t, rng)
        print(f"  sign-flip test on scores, {n:>3} cases: {rate:.3f}")
    for n in SIZES:
        rate = mcnemar_false_positives(n, t, rng)
        print(f"  McNemar on pass/fail,     {n:>3} cases: {rate:.3f}")


if __name__ == "__main__":
    main()
