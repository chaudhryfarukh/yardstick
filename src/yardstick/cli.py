"""Command-line interface: `yardstick run`, `yardstick compare`, `yardstick report`.

Exit codes: 0 success, 1 a statistically significant regression (compare) or a missed
threshold (run), 2 bad input or a failed run, 130 interrupted.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.logging import RichHandler
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn
from rich.table import Table

from yardstick import __version__
from yardstick.cache import CacheMode, ResponseCache
from yardstick.compare import Comparison, compare_runs
from yardstick.errors import YardstickError
from yardstick.journal import SampleJournal
from yardstick.pricing import load_pricing
from yardstick.report import render_report
from yardstick.results import load_run, save_run
from yardstick.runner import RunOptions, run_suite
from yardstick.stats import Interval, IntervalMethod
from yardstick.suite import load_suite
from yardstick.summary import ModelSummary, summarize, threshold_misses

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Evaluate and regression-test LLM prompts.",
)
out = Console()
err = Console(stderr=True)


class CacheChoice(StrEnum):
    use = "use"
    refresh = "refresh"
    off = "off"
    only = "only"


class IntervalChoice(StrEnum):
    auto = "auto"
    t = "t"
    bca = "bca"
    percentile = "percentile"


EXIT_REGRESSION = 1
EXIT_THRESHOLD = 1
EXIT_ERROR = 2
EXIT_INTERRUPTED = 130


class _JsonFormatter(logging.Formatter):
    _standard = set(logging.makeLogRecord({}).__dict__) | {"message", "asctime"}

    def format(self, record: logging.LogRecord) -> str:
        data: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname.lower(),
            "logger": record.name,
            "msg": record.getMessage(),
        }
        data.update({k: v for k, v in record.__dict__.items() if k not in self._standard})
        return json.dumps(data, default=str, ensure_ascii=False)


def _configure_logging(verbose: int, log_json: bool) -> None:
    level = logging.WARNING - 10 * min(verbose, 2)
    handler: logging.Handler
    if log_json:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(_JsonFormatter())
    else:
        handler = RichHandler(console=err, show_path=False, show_time=False)
    root = logging.getLogger("yardstick")
    root.handlers[:] = [handler]
    root.setLevel(level)
    root.propagate = False


@contextmanager
def _user_errors() -> Iterator[None]:
    try:
        yield
    except YardstickError as exc:
        err.print(f"[bold red]error:[/] {exc}", highlight=False)
        raise typer.Exit(EXIT_ERROR) from None
    except KeyboardInterrupt:
        err.print(
            "interrupted; finished calls are in the cache, and a run with --jsonl continues "
            "with --resume"
        )
        raise typer.Exit(EXIT_INTERRUPTED) from None


@app.callback()
def main(
    verbose: Annotated[
        int, typer.Option("-v", "--verbose", count=True, help="-v info, -vv debug")
    ] = 0,
    log_json: Annotated[bool, typer.Option("--log-json", help="Log JSON lines to stderr")] = False,
) -> None:
    _configure_logging(verbose, log_json)


@app.command()
def version() -> None:
    """Print the version."""
    out.print(__version__)


def _ci(interval: Interval | None, percent: bool = False) -> str:
    if interval is None:
        return "-"
    if percent:
        return f"{interval.estimate:.0%} [{interval.low * 100:.0f}-{interval.high * 100:.0f}]"
    return f"{interval.estimate:.3f} [{interval.low:.3f}, {interval.high:.3f}]"


def _seconds(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}s"


def _money(value: float | None) -> str:
    return "-" if value is None else f"${value:.4f}"


def _summary_table(title: str, summaries: list[ModelSummary]) -> Table:
    table = Table(title=title, title_justify="left")
    for name in ("model", "score", "pass rate", "flaky", "errors", "p50 / p95 latency",
                 "tokens in / out", "cost incl. judge"):  # fmt: skip
        table.add_column(name, justify="left" if name == "model" else "right")
    for s in summaries:
        if s.cost_usd is None:
            # No price for the model: say so rather than pass judge spend off as the total.
            cost = "no price" if s.judge_cost_usd is None else f"judge {_money(s.judge_cost_usd)}"
        else:
            cost = _money(s.cost_usd + (s.judge_cost_usd or 0))
        table.add_row(
            s.model,
            _ci(s.score),
            _ci(s.pass_rate, percent=True),
            f"{len(s.flaky_cases)}/{s.cases}",
            str(s.errors),
            f"{_seconds(s.latency_p50)} / {_seconds(s.latency_p95)}",
            f"{s.input_tokens:,} / {s.output_tokens:,}",
            cost,
        )
    return table


def _judge_notes(summaries: list[ModelSummary]) -> list[str]:
    notes = []
    for s in summaries:
        j = s.judge
        parts = []
        if j.pairwise_items and j.position_consistency is not None:
            parts.append(
                f"pairwise verdicts stable under order swap {j.position_consistency:.0%} "
                f"of {j.pairwise_items} (inconsistent: {j.flips_to_first} always picked "
                f"the first slot, {j.flips_to_second} the second, {j.flips_other} a tie "
                "in one order only)"
            )
        if j.pointwise_items:
            alpha = "undefined" if j.pointwise_alpha is None else f"{j.pointwise_alpha:.2f}"
            parts.append(f"self-agreement alpha {alpha} over {j.pointwise_items} items")
        if parts:
            notes.append(f"judge on {s.model}: " + "; ".join(parts))
        r = s.refusals
        if r is not None:
            notes.append(
                f"refusals on {s.model}: declined {r.over_refused} of {r.should_answer} samples "
                f"it should answer, answered {r.under_refused} of {r.should_refuse} it should "
                "decline"
            )
    return notes


@app.command()
def run(
    suite_path: Annotated[Path, typer.Argument(help="Suite YAML file")],
    output: Annotated[
        Path | None, typer.Option("--out", "-o", help="Run file (default runs/<suite>-<time>.json)")
    ] = None,
    model: Annotated[
        list[str] | None, typer.Option("--model", "-m", help="Only this model id (repeatable)")
    ] = None,
    repeats: Annotated[int | None, typer.Option(min=1, help="Override the suite's repeats")] = None,
    concurrency: Annotated[
        int | None, typer.Option("--concurrency", "-j", min=1, help="Parallel calls")
    ] = None,
    fake: Annotated[
        bool, typer.Option("--fake", help="Answer with the suite's fake script, offline")
    ] = False,
    cache: Annotated[
        CacheChoice, typer.Option(help="'only' replays the cache and fails on a miss")
    ] = CacheChoice.use,
    cache_dir: Annotated[
        Path, typer.Option(envvar="YARDSTICK_CACHE_DIR", help="Response cache directory")
    ] = Path(".yardstick-cache"),
    pricing: Annotated[Path | None, typer.Option(help="Extra pricing YAML")] = None,
    jsonl: Annotated[
        Path | None, typer.Option(help="Also stream each sample to this JSON Lines file")
    ] = None,
    resume: Annotated[
        bool, typer.Option("--resume", help="Keep the samples already in --jsonl, run the rest")
    ] = False,
) -> None:
    """Run a suite and write a run file."""
    if resume and jsonl is None:
        err.print("[bold red]error:[/] --resume needs --jsonl FILE: the stream to resume from")
        raise typer.Exit(EXIT_ERROR)
    stream = SampleJournal(jsonl, resume=resume) if jsonl else nullcontext()
    with _user_errors(), stream as journal:
        mode: CacheMode = cache.value
        suite = load_suite(suite_path)
        prices = load_pricing(suite.resolve(suite.pricing) if suite.pricing else None, pricing)
        options = RunOptions(
            repeats=repeats,
            concurrency=concurrency,
            models=model or [],
            fake=fake,
            cache=None if mode == "off" else ResponseCache(cache_dir, mode),
            pricing=prices,
            journal=journal,
        )
        n_models = len(model) if model else len(suite.models)
        total = n_models * len(suite.cases) * (repeats or suite.repeats)
        with Progress(
            TextColumn("{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            console=err,
            transient=True,
        ) as progress:
            task = progress.add_task(f"running {suite.name}", total=total)
            result = asyncio.run(
                run_suite(suite, options, on_sample=lambda _: progress.advance(task))
            )

        summaries = summarize(result, seed=suite.seed)
        stamp = result.started_at.strftime("%Y%m%dT%H%M%SZ")
        path = output or Path("runs") / f"{suite.name}-{stamp}.json"
        save_run(result, path, summary=[s.model_dump(mode="json") for s in summaries])

        methods = sorted({s.score.method for s in summaries if s.score is not None})
        title = (
            f"{suite.name}: {len(suite.cases)} cases x {result.repeats} repeats "
            f"(95% CIs; score: {', '.join(methods) or '-'}, pass rate: wilson)"
        )
        out.print(_summary_table(title, summaries))
        for note in _judge_notes(summaries):
            out.print(note, highlight=False)
        if result.simulated:
            out.print("[yellow]fake provider: outputs, latencies and token counts are "
                      "simulated[/]")  # fmt: skip
        if options.cache is not None and options.cache.hits:
            out.print(f"{options.cache.hits} responses replayed from cache")
        out.print(f"wrote {path}", highlight=False)
        if journal is not None:
            if journal.dropped_tail:
                out.print("dropped a torn last line from the stream", highlight=False)
            if journal.restored:
                out.print(f"{journal.restored} samples kept from the stream, not re-run")
            out.print(f"samples streamed to {journal.path}", highlight=False)

        misses = []
        for s in summaries:
            thresholds = suite.thresholds_for(s.model)
            if thresholds is not None:
                misses.extend(threshold_misses(s, thresholds))
        for miss in misses:
            out.print(f"[bold red]threshold missed:[/] {miss}", highlight=False)
    if misses:
        raise typer.Exit(EXIT_THRESHOLD)


def _comparison_table(comparison: Comparison) -> Table:
    table = Table(title_justify="left")
    for name in ("model", "metric", "n", "base", "candidate", "diff [95% CI]", "p (Holm)",
                 "verdict"):  # fmt: skip
        table.add_column(
            name, justify="left" if name in ("model", "metric", "verdict") else "right"
        )
    for m in comparison.metrics:
        verdict = (
            "[bold red]regression[/]"
            if m.regression
            else "[green]improvement[/]"
            if m.improvement
            else "not significant"
        )
        fmt = "{:.0%}" if m.metric == "pass_rate" else "{:.3f}"
        table.add_row(
            m.model,
            m.metric,
            str(m.n),
            fmt.format(m.base),
            fmt.format(m.candidate),
            f"{m.diff:+.3f} [{m.low:+.3f}, {m.high:+.3f}]",
            f"{m.p_adjusted:.4f}",
            verdict,
        )
    return table


def _drops_table(comparison: Comparison, model: str, limit: int) -> Table | None:
    drops = comparison.drops(model)
    if not drops:
        return None
    better = sum(1 for c in comparison.changes if c.model == model and c not in drops)
    shown = f"the {limit} largest drops" if len(drops) > limit else "largest drop first"
    table = Table(
        title=f"{model}: {len(drops)} cases worse, {better} better ({shown})",
        title_justify="left",
    )
    numeric = ("base", "candidate", "change")
    for name in ("case", *numeric, "verdict", "scorers that dropped"):
        table.add_column(name, justify="right" if name in numeric else "left")
    for change in drops[:limit]:
        verdict: str = change.flip or (
            "still passing" if change.candidate_passed else "still failing"
        )
        if change.flaky:
            verdict += " (flaky)"
        moved = [f"{name} {d:+.2f}" for name, d in change.scorers.items() if d < 0]
        table.add_row(
            change.case,
            f"{change.base:.3f}",
            f"{change.candidate:.3f}",
            f"{change.delta:+.3f}",
            f"[red]{verdict}[/]" if change.flip else verdict,
            ", ".join(moved[:3]),
        )
    return table


@app.command()
def compare(
    base: Annotated[Path, typer.Argument(help="Run file for the baseline")],
    candidate: Annotated[Path, typer.Argument(help="Run file for the change")],
    alpha: Annotated[float, typer.Option(min=0.0, max=0.5, help="Significance level")] = 0.05,
    min_effect: Annotated[
        float, typer.Option(min=0.0, help="Ignore drops smaller than this (score units)")
    ] = 0.0,
    model: Annotated[
        list[str] | None, typer.Option("--model", "-m", help="Only this model id (repeatable)")
    ] = None,
    json_out: Annotated[Path | None, typer.Option("--json", help="Write the comparison")] = None,
    interval: Annotated[
        IntervalChoice | None,
        typer.Option(help="Interval for the differences (default: the candidate run's)"),
    ] = None,
    explain: Annotated[
        int, typer.Option(min=0, help="Show this many of the worst per-case changes per model")
    ] = 5,
) -> None:
    """Compare two runs. Exits 1 when a regression is statistically significant."""
    with _user_errors():
        method: IntervalMethod | None = interval.value if interval else None
        comparison = compare_runs(
            load_run(base), load_run(candidate), alpha=alpha, min_effect=min_effect,
            models=model or None, interval=method,
        )  # fmt: skip
        for warning in comparison.warnings:
            err.print(f"[yellow]warning:[/] {warning}", highlight=False)
        out.print(_comparison_table(comparison))
        if explain:
            for label in dict.fromkeys(m.model for m in comparison.metrics):
                table = _drops_table(comparison, label, explain)
                if table is not None:
                    out.print(table)
        if json_out is not None:
            json_out.write_text(comparison.model_dump_json(indent=1), encoding="utf-8")

    if comparison.regressed:
        out.print(f"[bold red]regression detected[/] (alpha {alpha}, Holm-adjusted)")
        raise typer.Exit(EXIT_REGRESSION)
    out.print("[green]no statistically significant regression[/]")


@app.command()
def report(
    run_path: Annotated[Path, typer.Argument(help="Run file to report on")],
    output: Annotated[
        Path | None, typer.Option("--out", "-o", help="HTML file (default: next to the run)")
    ] = None,
    baseline: Annotated[
        Path | None, typer.Option(help="Baseline run file: adds a paired comparison section")
    ] = None,
) -> None:
    """Write a single self-contained HTML report for a run."""
    with _user_errors():
        result = load_run(run_path)
        base_run = load_run(baseline) if baseline is not None else None
        comparison = compare_runs(base_run, result) if base_run is not None else None
        html = render_report(
            result,
            summarize(result, seed=result.seed),
            comparison,
            baseline=base_run,
            baseline_label=baseline.name if baseline else None,
        )
        path = output or run_path.with_suffix(".html")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(html, encoding="utf-8")
        out.print(f"wrote {path}", highlight=False)
