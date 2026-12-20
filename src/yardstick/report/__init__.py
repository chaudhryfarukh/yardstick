"""Render a run (and optionally a comparison) as one self-contained HTML file."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from typing import Any

import jinja2

from yardstick import __version__
from yardstick.compare import Comparison
from yardstick.report.charts import IntervalRow, RangeRow, heat_level, interval_chart, range_chart
from yardstick.report.diff import flipped_cases
from yardstick.results import RunResult, Sample
from yardstick.summary import ModelSummary

_ENV = jinja2.Environment(
    loader=jinja2.PackageLoader("yardstick.report", "templates"),
    # Model output is untrusted text going into HTML: escape everything by default.
    autoescape=True,
    undefined=jinja2.StrictUndefined,
    trim_blocks=True,
    lstrip_blocks=True,
)
_MAX_FAILURES_PER_MODEL = 40
_MAX_FLIPS_PER_MODEL = 12
_MAX_OUTPUT_CHARS = 2_000
_METHOD_NAMES = {
    "t": "Student t",
    "bca": "BCa bootstrap",
    "percentile": "percentile bootstrap",
}


def _pct(value: float) -> str:
    return f"{value * 100:.0f}%"


def _score_rows(summaries: list[ModelSummary]) -> list[IntervalRow]:
    return [
        IntervalRow(
            label=s.model,
            estimate=s.score.estimate,
            low=s.score.low,
            high=s.score.high,
            value_text=f"{s.score.estimate:.3f} [{s.score.low:.2f}, {s.score.high:.2f}]",
            title=f"{s.model}: mean score {s.score.estimate:.3f}, 95% CI "
            f"{s.score.low:.3f} to {s.score.high:.3f}, {s.cases} cases",
        )
        for s in summaries
        if s.score is not None
    ]


def _pass_rows(summaries: list[ModelSummary]) -> list[IntervalRow]:
    return [
        IntervalRow(
            label=s.model,
            estimate=s.pass_rate.estimate,
            low=s.pass_rate.low,
            high=s.pass_rate.high,
            value_text=f"{_pct(s.pass_rate.estimate)} [{_pct(s.pass_rate.low)}, "
            f"{_pct(s.pass_rate.high)}]",
            title=f"{s.model}: {_pct(s.pass_rate.estimate)} of {s.cases} cases pass, "
            f"95% CI {_pct(s.pass_rate.low)} to {_pct(s.pass_rate.high)}",
        )
        for s in summaries
        if s.pass_rate is not None
    ]


def _latency_rows(summaries: list[ModelSummary]) -> list[RangeRow]:
    return [
        RangeRow(
            label=s.model,
            first=s.latency_p50,
            second=s.latency_p95,
            value_text=f"{s.latency_p50:.2f}s / {s.latency_p95:.2f}s",
            title=f"{s.model}: p50 {s.latency_p50:.2f}s, p95 {s.latency_p95:.2f}s",
        )
        for s in summaries
        if s.latency_p50 is not None and s.latency_p95 is not None
    ]


def _score_methods(summaries: list[ModelSummary]) -> str:
    used = sorted({s.score.method for s in summaries if s.score is not None})
    return ", ".join(_METHOD_NAMES.get(m, m) for m in used) or "none"


def _comparison_rows(comparison: Comparison) -> list[IntervalRow]:
    rows = []
    for m in comparison.metrics:
        tone = "bad" if m.regression else "good" if m.improvement else "series"
        verdict = "regression" if m.regression else "improvement" if m.improvement else "n.s."
        rows.append(
            IntervalRow(
                label=f"{m.model} / {m.metric.replace('_', ' ')}",
                estimate=m.diff,
                low=m.low,
                high=m.high,
                value_text=f"{m.diff:+.3f}  p={m.p_adjusted:.3f}  {verdict}",
                title=f"{m.model} {m.metric}: change {m.diff:+.3f}, 95% CI {m.low:+.3f} to "
                f"{m.high:+.3f}, Holm-adjusted p {m.p_adjusted:.4f}, {m.n} paired cases",
                tone=tone,
            )
        )
    return rows


def _symmetric_bound(rows: list[IntervalRow]) -> float:
    extent = max((max(abs(r.low), abs(r.high)) for r in rows), default=0.1)
    return max(0.05, extent * 1.15)


def _failures(run: RunResult) -> dict[str, tuple[list[Sample], int]]:
    out: dict[str, list[Sample]] = defaultdict(list)
    for sample in run.samples:
        if sample.passed is False or not sample.ok:
            out[sample.model].append(sample)
    # Errors first: they usually point at a broken suite or provider, not a weak model.
    return {
        model: (sorted(samples, key=lambda s: s.ok)[:_MAX_FAILURES_PER_MODEL], len(samples))
        for model, samples in out.items()
    }


def render_report(
    run: RunResult,
    summaries: list[ModelSummary],
    comparison: Comparison | None = None,
    *,
    baseline: RunResult | None = None,
    baseline_label: str | None = None,
) -> str:
    duration = (run.finished_at - run.started_at).total_seconds()
    charts: dict[str, Any] = {
        "score": interval_chart(
            _score_rows(summaries), low=0, high=1, tick_format=lambda v: f"{v:g}",
            aria="Mean score per model with 95% confidence intervals",
        ),
        "pass": interval_chart(
            _pass_rows(summaries), low=0, high=1, tick_format=_pct,
            aria="Pass rate per model with 95% confidence intervals",
        ),
        "latency": range_chart(
            _latency_rows(summaries), tick_format=lambda v: f"{v:g}s",
            aria="Median and 95th percentile latency per model",
        ),
        "comparison": None,
    }  # fmt: skip
    if comparison is not None and comparison.metrics:
        rows = _comparison_rows(comparison)
        bound = _symmetric_bound(rows)
        charts["comparison"] = interval_chart(
            rows, low=-bound, high=bound, tick_format=lambda v: f"{v:+g}" if v else "0",
            aria="Change from baseline with 95% confidence intervals", reference=0.0,
        )  # fmt: skip

    cells: dict[tuple[str, str], Any] = {}
    for s in summaries:
        for c in s.per_case:
            cells[(c.case, s.model)] = c

    # Diffs need the baseline's outputs, which a Comparison doesn't carry.
    flipped = {}
    if comparison is not None and baseline is not None:
        flipped = flipped_cases(
            baseline,
            run,
            comparison.changes,
            limit=_MAX_FLIPS_PER_MODEL,
            max_chars=_MAX_OUTPUT_CHARS,
        )

    template = _ENV.get_template("report.html.j2")
    return template.render(
        run=run,
        infos={m.label: m for m in run.models},
        summaries=summaries,
        score_methods=_score_methods(summaries),
        comparison=comparison,
        baseline_label=baseline_label,
        charts=charts,
        cells=cells,
        heat_level=heat_level,
        failures=_failures(run),
        flipped=flipped,
        max_flips=_MAX_FLIPS_PER_MODEL,
        has_judge=any(s.judge.pairwise_items or s.judge.pointwise_items for s in summaries),
        duration=duration,
        generated_by=__version__,
        max_output=_MAX_OUTPUT_CHARS,
        fmt_time=lambda t: datetime.strftime(t, "%Y-%m-%d %H:%M UTC"),
    )
