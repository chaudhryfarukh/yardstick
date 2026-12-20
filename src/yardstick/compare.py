"""Paired comparison of two runs, for deciding whether a change made things worse.

Cases are matched by id, so each case is compared with itself: case difficulty varies far
more than the effect of a prompt edit, and pairing removes that variation. Two tests per
model: a paired test on the mean score, and an exact McNemar test on pass/fail. Their
p-values are Holm-adjusted together, so adding models or metrics does not inflate the
chance of a false alarm in CI. Holm makes no assumption about how the tests depend on
each other, which matters here: the score and pass-rate tests of one model are computed
from the same cases and are strongly correlated.

The per-case changes that come with a comparison explain a verdict; they are not tested
one by one. With 100 cases, a test per case at 0.05 would flag about five of them when
nothing changed but the sampling.
"""

from __future__ import annotations

from collections import defaultdict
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


class CaseChange(BaseModel):
    """How one case moved between the runs, and which scorers moved it."""

    model: str
    case: str
    tags: list[str] = Field(default_factory=list)
    base: float
    candidate: float
    delta: float
    base_passed: bool
    candidate_passed: bool
    # Flaky in either run: its verdict was partly luck, so a flip there is weak evidence.
    flaky: bool = False
    # Change in each scorer's mean value on this case, largest drop first.
    scorers: dict[str, float] = Field(default_factory=dict)

    @property
    def flip(self) -> Literal["newly failing", "newly passing"] | None:
        if self.base_passed and not self.candidate_passed:
            return "newly failing"
        if self.candidate_passed and not self.base_passed:
            return "newly passing"
        return None


class Comparison(BaseModel):
    alpha: float
    min_effect: float
    interval: IntervalMethod = "auto"
    metrics: list[MetricComparison]
    # Cases whose score or verdict changed, worst first.
    changes: list[CaseChange] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    @property
    def regressed(self) -> bool:
        return any(m.regression for m in self.metrics)

    def drops(self, model: str) -> list[CaseChange]:
        """Cases that got worse on `model`, worst first."""
        return [
            c
            for c in self.changes
            if c.model == model and (c.delta < 0 or c.flip == "newly failing")
        ]


def _scored(run: RunResult, model: str) -> dict[str, CaseSummary]:
    samples = [s for s in run.samples if s.model == model]
    return {c.case: c for c in case_summaries(samples, [c.id for c in run.cases]) if c.scored}


def _scorer_means(run: RunResult, model: str) -> dict[str, dict[str, float]]:
    values: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for sample in run.samples:
        if sample.model == model and sample.ok:
            for result in sample.scores:
                if result.value is not None:
                    values[sample.case][result.scorer].append(result.value)
    return {
        case: {name: sum(v) / len(v) for name, v in by_scorer.items()}
        for case, by_scorer in values.items()
    }


def _case_changes(
    base: RunResult,
    candidate: RunResult,
    model: str,
    ids: list[str],
    b: dict[str, CaseSummary],
    c: dict[str, CaseSummary],
) -> list[CaseChange]:
    tags = {info.id: info.tags for info in candidate.cases}
    base_scorers, cand_scorers = _scorer_means(base, model), _scorer_means(candidate, model)
    out = []
    for case in ids:
        before, after = b[case].score or 0.0, c[case].score or 0.0
        if before == after and b[case].passed == c[case].passed:
            continue
        old, new = base_scorers.get(case, {}), cand_scorers.get(case, {})
        moved = {name: new[name] - old[name] for name in new if name in old}
        out.append(
            CaseChange(
                model=model,
                case=case,
                tags=tags.get(case, []),
                base=before,
                candidate=after,
                delta=after - before,
                base_passed=bool(b[case].passed),
                candidate_passed=bool(c[case].passed),
                flaky=b[case].flaky or c[case].flaky,
                scorers=dict(sorted(moved.items(), key=lambda kv: kv[1])),
            )
        )
    # Worst first; among equal drops, a case that stopped passing comes first.
    return sorted(out, key=lambda ch: (ch.delta, ch.flip != "newly failing", ch.case))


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
    changes: list[CaseChange] = []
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
        changes.extend(_case_changes(base, candidate, label, ids, b, c))

    for metric, adjusted in zip(
        metrics, stats.holm_adjust([m.p_value for m in metrics]), strict=True
    ):
        metric.p_adjusted = adjusted
        significant = adjusted < alpha
        metric.regression = significant and metric.diff < -min_effect
        metric.improvement = significant and metric.diff > min_effect
    return Comparison(
        alpha=alpha,
        min_effect=min_effect,
        interval=method,
        metrics=metrics,
        changes=changes,
        warnings=warnings,
    )
