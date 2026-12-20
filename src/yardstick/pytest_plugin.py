"""Run yardstick suites from pytest, so evals sit next to the tests they guard.

    pytest --yardstick evals/extraction.yaml [--yardstick-fake]

adds one test per model in the suite, which fails when the model misses the suite's
`thresholds` (a suite without thresholds only has to run). For anything else, mark a
test and assert on the result:

    @pytest.mark.yardstick("extraction.yaml", fake=True)
    def test_extraction(yardstick_run):
        assert yardstick_run.summary("sonnet").pass_rate.low >= 0.8

A marker's suite path is relative to the test file. Each suite runs once per pytest
session however many tests use it, through the usual response cache.

pytest loads this module in every session where yardstick is installed, so it imports
nothing from yardstick until a suite is actually asked for.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from yardstick.cache import CacheMode
    from yardstick.results import RunResult
    from yardstick.suite import Suite
    from yardstick.summary import ModelSummary

_MARKER_OPTIONS = frozenset({"fake", "models", "repeats", "cache"})
_RESULTS = pytest.StashKey[dict[tuple[Any, ...], "Evaluation"]]()


@dataclass
class Evaluation:
    """A finished run of one suite, with its per-model summaries."""

    suite: Suite
    run: RunResult
    summaries: dict[str, ModelSummary] = field(default_factory=dict)

    def summary(self, model: str) -> ModelSummary:
        try:
            return self.summaries[model]
        except KeyError:
            raise KeyError(f"no model {model!r} in this run: {', '.join(self.summaries)}") from None

    def misses(self, model: str | None = None) -> list[str]:
        """Thresholds missed, for one model or all of them."""
        from yardstick.summary import threshold_misses

        out = []
        for label, summary in self.summaries.items():
            thresholds = self.suite.thresholds_for(label)
            if thresholds is not None and model in (None, label):
                out.extend(threshold_misses(summary, thresholds))
        return out

    def assert_thresholds(self) -> None:
        __tracebackhide__ = True
        misses = self.misses()
        if misses:
            raise AssertionError("\n".join(misses))


def evaluate(
    path: Path,
    *,
    fake: bool = False,
    models: list[str] | None = None,
    repeats: int | None = None,
    cache: CacheMode = "use",
    cache_dir: Path | None = None,
) -> Evaluation:
    """Load a suite, run it and summarise it, as `yardstick run` does."""
    from yardstick.cache import ResponseCache
    from yardstick.pricing import load_pricing
    from yardstick.runner import RunOptions, run_suite
    from yardstick.suite import load_suite
    from yardstick.summary import summarize

    if cache not in ("use", "refresh", "off", "only"):
        raise ValueError(f"unknown cache mode {cache!r}")
    suite = load_suite(path)
    root = cache_dir or Path(os.environ.get("YARDSTICK_CACHE_DIR", ".yardstick-cache"))
    options = RunOptions(
        repeats=repeats,
        models=models or [],
        fake=fake,
        cache=None if cache == "off" else ResponseCache(root, cache),
        pricing=load_pricing(suite.resolve(suite.pricing) if suite.pricing else None),
    )
    run = asyncio.run(run_suite(suite, options))
    summaries = summarize(run, seed=suite.seed)
    return Evaluation(suite, run, {s.model: s for s in summaries})


def _evaluate_once(config: pytest.Config, path: Path, **options: Any) -> Evaluation:
    from yardstick.errors import YardstickError

    results = config.stash.setdefault(_RESULTS, {})
    key = (path.resolve(), *sorted((k, repr(v)) for k, v in options.items()))
    if key not in results:
        cache_dir = config.getoption("yardstick_cache_dir")
        try:
            results[key] = evaluate(
                path, cache_dir=Path(cache_dir) if cache_dir else None, **options
            )
        except YardstickError as exc:
            pytest.fail(f"yardstick: {exc}", pytrace=False)
    return results[key]


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("yardstick")
    group.addoption(
        "--yardstick",
        action="append",
        default=[],
        metavar="SUITE",
        help="Run a yardstick suite: one test per model, failing on missed thresholds.",
    )
    group.addoption(
        "--yardstick-fake",
        action="store_true",
        help="Answer with each suite's fake script, offline.",
    )
    group.addoption(
        "--yardstick-cache-dir",
        default=None,
        metavar="DIR",
        help="Response cache directory (default: $YARDSTICK_CACHE_DIR or .yardstick-cache).",
    )


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "yardstick(suite, *, fake, models, repeats, cache): run a yardstick suite and hand "
        "the result to the yardstick_run fixture",
    )


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(
    session: pytest.Session, config: pytest.Config, items: list[pytest.Item]
) -> None:
    # tryfirst, so -k and -m see these items too.
    for suite in config.getoption("yardstick"):
        path = Path(suite).resolve()
        if not path.is_file():
            raise pytest.UsageError(f"--yardstick {suite}: no such file")
        items.extend(SuiteFile.from_parent(session, path=path).collect())


class SuiteFile(pytest.File):
    def collect(self) -> Iterator[ModelItem]:
        from yardstick.errors import YardstickError
        from yardstick.suite import load_suite

        try:
            suite = load_suite(self.path)
        except YardstickError as exc:
            raise pytest.UsageError(f"--yardstick {self.path}: {exc}") from None
        for model in suite.models:
            yield ModelItem.from_parent(self, name=model.label)


class ModelItem(pytest.Item):
    def runtest(self) -> None:
        evaluation = _evaluate_once(
            self.config, self.path, fake=self.config.getoption("yardstick_fake")
        )
        misses = evaluation.misses(self.name)
        if misses:
            raise ThresholdMissed(misses)

    def repr_failure(
        self,
        excinfo: pytest.ExceptionInfo[BaseException],
        style: Any = None,
    ) -> str | Any:
        if isinstance(excinfo.value, ThresholdMissed):
            return "\n".join(excinfo.value.misses)
        return super().repr_failure(excinfo, style=style)

    def reportinfo(self) -> tuple[Path, int | None, str]:
        return self.path, None, f"yardstick {self.path.name} [{self.name}]"


class ThresholdMissed(Exception):
    def __init__(self, misses: list[str]) -> None:
        super().__init__("; ".join(misses))
        self.misses = misses


@pytest.fixture
def yardstick_run(request: pytest.FixtureRequest) -> Evaluation:
    """The result of the suite named by the test's `yardstick` marker."""
    marker = request.node.get_closest_marker("yardstick")
    if marker is None or len(marker.args) != 1:
        pytest.fail("yardstick_run needs @pytest.mark.yardstick(<suite path>)", pytrace=False)
    unknown = set(marker.kwargs) - _MARKER_OPTIONS
    if unknown:
        pytest.fail(f"unknown yardstick marker options: {', '.join(sorted(unknown))}")
    options = dict(marker.kwargs)
    options.setdefault("fake", request.config.getoption("yardstick_fake"))
    path = Path(request.node.path).parent / marker.args[0]
    return _evaluate_once(request.config, path, **options)
