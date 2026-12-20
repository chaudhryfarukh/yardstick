"""Paired comparison of two runs, for deciding whether a change made things worse.

Cases are matched by id, so each case is compared with itself: case difficulty varies far
more than the effect of a prompt edit, and pairing removes that variation. Two tests per
model: a paired test on the mean score, and an exact McNemar test on pass/fail. Their
p-values are Holm-adjusted together, so adding models or metrics does not inflate the
chance of a false alarm in CI.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from yardstick import stats
from yardstick.errors import RunFileError
from yardstick.results import RunResult
from yardstick.stats import IntervalMethod
from yardstick.summary import CaseSummary, case_summaries

Metric = Literal["score", "pass_rate"]
_LOW_POWER_CASES = 10


class MetricComparison(BaseModel):
    model: str
    metric: Metric
    n: int
    base: float
    candidate: float
    diff: float
    low: float
    high: float
    p_value: float
    p_adjusted: float = 1.0
    regression: bool = False
    improvement: bool = False
    newly_failing: list[str] = Field(default_factory=list)
    newly_passing: list[str] = Field(default_factory=list)


class Comparison(BaseModel):
    alpha: float
    min_effect: float
    interval: IntervalMethod = "auto"
    metrics: list[MetricComparison]
    warnings: list[str] = Field(default_factory=list)

    @property
    def regressed(self) -> bool:
        return any(m.regression for m in self.metrics)


def _scored(run: RunResult, model: str) -> dict[str, CaseSummary]:
    samples = [s for s in run.samples if s.model == model]
    return {c.case: c for c in case_summaries(samples, [c.id for c in run.cases]) if c.scored}


def compare_runs(
    base: RunResult,
    candidate: RunResult,
    *,
    alpha: float = 0.05,
    min_effect: float = 0.0,
    models: list[str] | None = None,
    interval: IntervalMethod | None = None,
    seed: int | None = 0,
    resamples: int = stats.DEFAULT_RESAMPLES,
) -> Comparison:
    """Paired comparison per shared model. `interval` defaults to the candidate's."""
    method = interval or candidate.interval
    base_models = {m.label: m for m in base.models}
    cand_models = {m.label: m for m in candidate.models}
    shared = [label for label in base_models if label in cand_models]
    if models:
        missing = sorted(set(models) - set(shared))
        if missing:
            raise RunFileError(f"model {', '.join(missing)} is not in both runs")
        shared = [label for label in shared if label in models]
    if not shared:
        raise RunFileError("the runs have no model id in common")

    warnings: list[str] = []
    if base.suite != candidate.suite:
        warnings.append(f"comparing different suites: {base.suite!r} vs {candidate.suite!r}")
    if base.simulated or candidate.simulated:
        warnings.append("at least one run used the fake provider; results are simulated")
    for label in shared:
        if base_models[label].model != cand_models[label].model:
            warnings.append(
                f"{label}: model changed from {base_models[label].model} "
                f"to {cand_models[label].model}"
            )

    metrics: list[MetricComparison] = []
    for label in shared:
        b, c = _scored(base, label), _scored(candidate, label)
        ids = [case for case in b if case in c]
        dropped = len(set(b) ^ set(c))
        if dropped:
            warnings.append(f"{label}: {dropped} cases were scored in only one run and are ignored")
        if not ids:
            warnings.append(f"{label}: no case was scored in both runs")
            continue
        if len(ids) < _LOW_POWER_CASES:
            warnings.append(
                f"{label}: only {len(ids)} paired cases; a non-significant result here is "
                "weak evidence of no change"
            )

        base_scores = [b[i].score or 0.0 for i in ids]
        cand_scores = [c[i].score or 0.0 for i in ids]
        diff = stats.paired_difference(
            base_scores, cand_scores, method=method, seed=seed, resamples=resamples,
            bounds=(-1.0, 1.0),
        )  # fmt: skip
        metrics.append(
            MetricComparison(
                model=label,
                metric="score",
                n=len(ids),
                base=diff.base_mean,
                candidate=diff.candidate_mean,
                diff=diff.diff,
                low=diff.low,
                high=diff.high,
                p_value=diff.p_value,
            )
        )

        base_pass = [bool(b[i].passed) for i in ids]
        cand_pass = [bool(c[i].passed) for i in ids]
        newly_failing = [
            i for i, bp, cp in zip(ids, base_pass, cand_pass, strict=True) if bp and not cp
        ]
        newly_passing = [
            i for i, bp, cp in zip(ids, base_pass, cand_pass, strict=True) if cp and not bp
        ]
        # The paired interval comes from stats; McNemar gives the p-value, since it is
        # exact for paired binary outcomes and uses only the cases that changed.
        flips = stats.paired_difference(
            [float(x) for x in base_pass], [float(x) for x in cand_pass], method=method,
            seed=seed, resamples=resamples, bounds=(-1.0, 1.0),
        )  # fmt: skip
        metrics.append(
            MetricComparison(
                model=label,
                metric="pass_rate",
                n=len(ids),
                base=flips.base_mean,
                candidate=flips.candidate_mean,
                diff=flips.diff,
                low=flips.low,
                high=flips.high,
                p_value=stats.mcnemar_exact(len(newly_failing), len(newly_passing)),
                newly_failing=newly_failing,
                newly_passing=newly_passing,
            )
        )

    for metric, adjusted in zip(
        metrics, stats.holm_adjust([m.p_value for m in metrics]), strict=True
    ):
        metric.p_adjusted = adjusted
        significant = adjusted < alpha
        metric.regression = significant and metric.diff < -min_effect
        metric.improvement = significant and metric.diff > min_effect
    return Comparison(
        alpha=alpha, min_effect=min_effect, interval=method, metrics=metrics, warnings=warnings
    )
