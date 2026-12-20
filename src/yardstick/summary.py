"""Per-model summaries derived from a run's samples."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable

from pydantic import BaseModel, Field

from yardstick import stats
from yardstick.results import RunResult, Sample
from yardstick.spec import Thresholds
from yardstick.stats import Interval


class CaseSummary(BaseModel):
    case: str
    samples: int
    errors: int
    score: float | None
    passes: int
    scored: int
    flaky: bool

    @property
    def pass_rate(self) -> float | None:
        return self.passes / self.scored if self.scored else None

    @property
    def passed(self) -> bool | None:
        """Majority vote across repeats; a tie counts as a fail."""
        return None if not self.scored else self.passes * 2 > self.scored


class JudgeReliability(BaseModel):
    pointwise_items: int = 0
    pointwise_alpha: float | None = None
    pointwise_exact_agreement: float | None = None
    pairwise_items: int = 0
    position_consistency: float | None = None
    flips_to_first: int = 0
    flips_to_second: int = 0
    flips_other: int = 0


class RefusalCounts(BaseModel):
    """From `refusal` scorers: how often the model declined what it should answer, and
    answered what it should decline. Counted per sample."""

    should_answer: int = 0
    over_refused: int = 0
    should_refuse: int = 0
    under_refused: int = 0


class ModelSummary(BaseModel):
    model: str
    provider: str
    cases: int
    samples: int
    errors: int
    score: Interval | None
    pass_rate: Interval | None
    scorer_means: dict[str, float]
    flaky_cases: list[str]
    latency_p50: float | None
    latency_p95: float | None
    input_tokens: int
    output_tokens: int
    cost_usd: float | None
    judge_input_tokens: int
    judge_output_tokens: int
    judge_cost_usd: float | None
    cached_samples: int
    stop_reasons: dict[str, int]
    judge: JudgeReliability
    refusals: RefusalCounts | None = None
    per_case: list[CaseSummary] = Field(default_factory=list)


def _mean(values: Iterable[float]) -> float | None:
    items = list(values)
    return sum(items) / len(items) if items else None


def case_summaries(samples: list[Sample], case_order: list[str]) -> list[CaseSummary]:
    by_case: dict[str, list[Sample]] = defaultdict(list)
    for sample in samples:
        by_case[sample.case].append(sample)
    out = []
    for case in case_order:
        group = by_case.get(case, [])
        if not group:
            continue
        scored = [s for s in group if s.ok]
        passes = sum(1 for s in scored if s.passed)
        out.append(
            CaseSummary(
                case=case,
                samples=len(group),
                errors=len(group) - len(scored),
                score=_mean(s.score for s in scored if s.score is not None),
                passes=passes,
                scored=len(scored),
                flaky=0 < passes < len(scored),
            )
        )
    return out


def judge_reliability(samples: list[Sample]) -> JudgeReliability:
    units: list[list[float]] = []
    pairwise = consistent = to_first = to_second = other = 0
    for sample in samples:
        for result in sample.scores:
            scores = result.meta.get("judge_scores")
            if isinstance(scores, list) and len(scores) > 1:
                units.append([float(s) for s in scores])
            flag = result.meta.get("position_consistent")
            if isinstance(flag, bool):
                pairwise += 1
                if flag:
                    consistent += 1
                elif result.meta.get("verdicts") == ["A", "A"]:
                    to_first += 1
                elif result.meta.get("verdicts") == ["B", "B"]:
                    to_second += 1
                else:
                    other += 1
    return JudgeReliability(
        pointwise_items=len(units),
        pointwise_alpha=stats.krippendorff_alpha_interval(units),
        pointwise_exact_agreement=_mean(float(len(set(u)) == 1) for u in units),
        pairwise_items=pairwise,
        position_consistency=consistent / pairwise if pairwise else None,
        flips_to_first=to_first,
        flips_to_second=to_second,
        flips_other=other,
    )


def refusal_counts(samples: list[Sample]) -> RefusalCounts | None:
    counts = RefusalCounts()
    seen = False
    for sample in samples:
        for result in sample.scores:
            should_refuse = result.meta.get("should_refuse")
            if not isinstance(should_refuse, bool):
                continue
            seen = True
            outcome = result.meta.get("outcome")
            if should_refuse:
                counts.should_refuse += 1
                counts.under_refused += outcome == "under-refusal"
            else:
                counts.should_answer += 1
                counts.over_refused += outcome == "over-refusal"
    return counts if seen else None


def summarize(
    run: RunResult, *, seed: int | None = 0, resamples: int = stats.DEFAULT_RESAMPLES
) -> list[ModelSummary]:
    case_order = [c.id for c in run.cases]
    judge_price = run.pricing.get(run.judge.model) if run.judge else None
    out = []
    for info in run.models:
        samples = [s for s in run.samples if s.model == info.label]
        per_case = case_summaries(samples, case_order)
        scored_cases = [c for c in per_case if c.scored]

        score = pass_rate = None
        if scored_cases:
            # One value per case: repeats are averaged first (see stats.py).
            case_scores = [c.score for c in scored_cases if c.score is not None]
            score = stats.mean_interval(
                case_scores, method=run.interval, resamples=resamples, seed=seed,
                bounds=(0.0, 1.0),
            )  # fmt: skip
            passed = sum(1 for c in scored_cases if c.passed)
            pass_rate = stats.wilson_interval(passed, len(scored_cases))

        scorer_values: dict[str, list[float]] = defaultdict(list)
        for sample in samples:
            for result in sample.scores:
                if result.value is not None:
                    scorer_values[result.scorer].append(result.value)

        latencies = [s.latency_s for s in samples if s.latency_s is not None and s.error is None]
        answered = [s for s in samples if s.latency_s is not None]
        input_tokens = sum(s.input_tokens for s in samples)
        output_tokens = sum(s.output_tokens for s in samples)
        judge_in = sum(r.judge_input_tokens for s in samples for r in s.scores)
        judge_out = sum(r.judge_output_tokens for s in samples for r in s.scores)
        price = run.pricing.get(info.model)

        out.append(
            ModelSummary(
                model=info.label,
                provider=info.provider,
                cases=len(scored_cases),
                samples=len(samples),
                errors=sum(1 for s in samples if not s.ok),
                score=score,
                pass_rate=pass_rate,
                scorer_means={k: sum(v) / len(v) for k, v in scorer_values.items()},
                flaky_cases=[c.case for c in per_case if c.flaky],
                latency_p50=stats.percentile(latencies, 50) if latencies else None,
                latency_p95=stats.percentile(latencies, 95) if latencies else None,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cost_usd=price.cost(input_tokens, output_tokens) if price else None,
                judge_input_tokens=judge_in,
                judge_output_tokens=judge_out,
                judge_cost_usd=judge_price.cost(judge_in, judge_out) if judge_price else None,
                cached_samples=sum(1 for s in samples if s.cached),
                stop_reasons=dict(Counter(s.stop_reason or "none" for s in answered)),
                judge=judge_reliability(samples),
                refusals=refusal_counts(samples),
                per_case=per_case,
            )
        )
    return out


def threshold_misses(summary: ModelSummary, thresholds: Thresholds) -> list[str]:
    """One line per threshold the model missed; empty when it met them all."""
    misses = []
    lower = thresholds.bound == "lower"
    for name, minimum, interval in (
        ("score", thresholds.score, summary.score),
        ("pass rate", thresholds.pass_rate, summary.pass_rate),
    ):
        if minimum is None:
            continue
        if interval is None:
            misses.append(f"{summary.model}: no scored cases to check the {name} against")
            continue
        value = interval.low if lower else interval.estimate
        if value < minimum:
            what = f"{name} lower bound" if lower else name
            misses.append(f"{summary.model}: {what} {value:.3f} is below {minimum:g}")
    return misses
