"""Check that yardstick's intervals and tests behave as advertised, by simulation.

    python scripts/calibration.py [--trials 2000]

For each method it draws many synthetic eval results where the truth is known, then
counts how often a 95% interval contains the true value (should be close to 95%) and how
often a test calls a non-existent difference significant at 0.05 (should be at most 5%).
The README quotes the output of one run of this script.
"""

from __future__ import annotations

import argparse

import numpy as np

from yardstick import stats


def bootstrap_coverage(n: int, trials: int, rng: np.random.Generator) -> float:
    # Per-case scores skewed towards 1, as eval scores usually are. Beta(4, 1.5) has
    # mean 4 / 5.5.
    true_mean = 4 / 5.5
    covered = 0
    for _ in range(trials):
        ci = stats.bootstrap_mean_ci(rng.beta(4, 1.5, n), resamples=2000, seed=rng)
        covered += ci.low <= true_mean <= ci.high
    return covered / trials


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

    print(f"{t} simulated suites per row, seed {args.seed}\n")
    sizes = (10, 30, 100)
    print("95% interval coverage (target 0.95)")
    for n in sizes:
        print(f"  bootstrap mean score,     {n:>3} cases: {bootstrap_coverage(n, t, rng):.3f}")
    for n in sizes:
        print(f"  Wilson pass rate p=0.85,  {n:>3} cases: {wilson_coverage(n, 0.85, t, rng):.3f}")
    print("\nfalse-positive rate at alpha 0.05, no real difference (target <= 0.05)")
    for n in sizes:
        rate = sign_flip_false_positives(n, t, rng)
        print(f"  sign-flip test on scores, {n:>3} cases: {rate:.3f}")
    for n in sizes:
        rate = mcnemar_false_positives(n, t, rng)
        print(f"  McNemar on pass/fail,     {n:>3} cases: {rate:.3f}")


if __name__ == "__main__":
    main()
