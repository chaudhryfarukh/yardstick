"""Run a suite: every selected model x case x repeat, concurrently, then score."""

from __future__ import annotations

import asyncio
import heapq
import itertools
import logging
import os
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime

from yardstick import __version__
from yardstick.cache import ResponseCache, cached_complete
from yardstick.errors import ProviderError, SuiteError, YardstickError
from yardstick.journal import JournalHeader, SampleJournal, SampleKey
from yardstick.pricing import Price
from yardstick.providers import Completion, Provider, Request, build_provider
from yardstick.providers.fake import FakeScript
from yardstick.results import (
    CaseInfo,
    ModelInfo,
    RunResult,
    Sample,
    ScorerInfo,
    combine,
)
from yardstick.scorers import ScoringContext
from yardstick.scorers.base import JudgeFn
from yardstick.spec import Case, ModelSpec
from yardstick.suite import Suite

log = logging.getLogger(__name__)

ProviderFactory = Callable[..., Provider]


@dataclass
class RunOptions:
    repeats: int | None = None
    concurrency: int | None = None
    models: Sequence[str] = ()
    fake: bool = False
    cache: ResponseCache | None = None
    pricing: dict[str, Price] = field(default_factory=dict)
    # Streams every sample as it finishes; the caller opens and closes it.
    journal: SampleJournal | None = None


class Slots:
    """A concurrency limit that serves waiting calls by priority, lowest first.

    With a plain semaphore every model call is queued before the first judge call, since
    all of them start at once and judge calls only exist once an answer is in. No sample
    then finishes until nearly every answer has arrived: the progress bar stalls, the
    sample stream stays empty, and an interrupted run has little to resume from. Judge
    calls get priority 0 and model calls 1, so samples finish steadily.
    """

    def __init__(self, size: int) -> None:
        self._free = size
        self._order = itertools.count()
        self._waiting: list[tuple[int, int, asyncio.Future[None]]] = []

    @asynccontextmanager
    async def __call__(self, priority: int) -> AsyncIterator[None]:
        if self._free and not self._waiting:
            self._free -= 1
        else:
            turn: asyncio.Future[None] = asyncio.get_running_loop().create_future()
            heapq.heappush(self._waiting, (priority, next(self._order), turn))
            try:
                await turn
            except asyncio.CancelledError:
                # Cancelled after being handed the slot: pass it on instead of losing it.
                # A turn cancelled while waiting is skipped by _release.
                if turn.done() and not turn.cancelled():
                    self._release()
                raise
        try:
            yield
        finally:
            self._release()

    def _release(self) -> None:
        while self._waiting:
            _, _, turn = heapq.heappop(self._waiting)
            if not turn.done():
                turn.set_result(None)
                return
        self._free += 1


def _info(spec: ModelSpec, params: dict[str, object]) -> ModelInfo:
    return ModelInfo(
        label=spec.label,
        provider=spec.provider,
        model=spec.model,
        base_url=spec.base_url,
        params=dict(params),
    )


def _select(suite: Suite, options: RunOptions) -> tuple[list[ModelSpec], ModelSpec | None]:
    models = suite.models
    if options.models:
        known = {m.label for m in models}
        unknown = sorted(set(options.models) - known)
        if unknown:
            raise SuiteError(f"no model with id {', '.join(unknown)} (have: {', '.join(known)})")
        models = [m for m in models if m.label in options.models]
    judge = suite.judge
    if options.fake:
        if suite.fake is None:
            raise SuiteError("--fake needs a 'fake:' section in the suite pointing at a script")
        models = [m.model_copy(update={"provider": "fake"}) for m in models]
        judge = judge.model_copy(update={"provider": "fake"}) if judge else None
    return models, judge


def _first_leaf(group: BaseExceptionGroup[BaseException]) -> BaseException:
    first = group.exceptions[0]
    return _first_leaf(first) if isinstance(first, BaseExceptionGroup) else first


async def run_suite(
    suite: Suite,
    options: RunOptions | None = None,
    *,
    on_sample: Callable[[Sample], None] | None = None,
    provider_factory: ProviderFactory = build_provider,
) -> RunResult:
    """Run every selected model x case x repeat. `on_sample` is called once per sample,
    first for any restored from a resumed journal, then as each new one finishes."""
    options = options or RunOptions()
    models, judge_spec = _select(suite, options)
    repeats = options.repeats or suite.repeats

    # Render every prompt before the first call, so a template error costs nothing.
    prompts = {case.id: suite.render(case) for case in suite.cases}

    model_infos = [_info(m, suite.params_for(m)) for m in models]
    judge_info = _info(judge_spec, judge_spec.params) if judge_spec else None
    started = datetime.now(UTC)
    restored: dict[SampleKey, Sample] = {}
    if options.journal is not None:
        restored, started = options.journal.start(
            JournalHeader(
                yardstick_version=__version__,
                suite=suite.name,
                suite_hash=suite.source_hash,
                started_at=started,
                repeats=repeats,
                models=model_infos,
                judge=judge_info,
            )
        )

    uses_fake = any(m.provider == "fake" for m in [*models, *([judge_spec] if judge_spec else [])])
    script = None
    if uses_fake and suite.fake is not None:
        script = FakeScript.load(suite.resolve(suite.fake.responses))

    providers: dict[str, Provider] = {}
    try:
        for spec in models:
            providers[spec.label] = provider_factory(spec, fake_script=script)
        judge_provider = provider_factory(judge_spec, fake_script=script) if judge_spec else None
    except BaseException:
        await asyncio.gather(*(p.aclose() for p in providers.values()))
        raise

    slots = Slots(options.concurrency or suite.concurrency)
    code_slots = asyncio.Semaphore(os.cpu_count() or 1)
    weights = {s.name: s.weight for s in suite.scorers}

    async def call(provider: Provider, request: Request, priority: int) -> tuple[Completion, bool]:
        async with slots(priority):
            return await cached_complete(provider, request, options.cache)

    judge_fn: JudgeFn | None = None
    if judge_provider is not None and judge_spec is not None:
        judge_model, judge_params = judge_spec.model, judge_spec.params

        async def judge(system: str, prompt: str, sample: int) -> Completion:
            request = Request(
                model=judge_model, prompt=prompt, system=system, params=judge_params,
                sample=sample,
            )  # fmt: skip
            completion, _ = await call(judge_provider, request, 0)
            return completion

        judge_fn = judge

    async def one(spec: ModelSpec, case: Case, repeat: int) -> Sample:
        system, prompt = prompts[case.id]
        request = Request(
            model=spec.model, prompt=prompt, system=system, params=suite.params_for(spec),
            sample=repeat,
        )  # fmt: skip
        try:
            completion, cached = await call(providers[spec.label], request, 1)
        except ProviderError as exc:
            if exc.fatal:
                raise
            log.warning("call failed: model=%s case=%s repeat=%d: %s", spec.label, case.id,
                        repeat, exc)  # fmt: skip
            sample = Sample(model=spec.label, case=case.id, repeat=repeat, error=str(exc))
        else:
            ctx = ScoringContext(
                case=case,
                task=prompt,
                repeat=repeat,
                judge=judge_fn,
                code_slots=code_slots,
            )
            scored = await asyncio.gather(*(s.score(completion.text, ctx) for s in suite.scorers))
            results = [r for r in scored if r is not None]
            score, passed, error = combine(results, weights)
            sample = Sample(
                model=spec.label,
                case=case.id,
                repeat=repeat,
                output=completion.text,
                error=error,
                latency_s=completion.latency_s,
                input_tokens=completion.input_tokens,
                output_tokens=completion.output_tokens,
                cached=cached,
                stop_reason=completion.stop_reason,
                served_model=completion.served_model,
                scores=results,
                score=score,
                passed=passed,
            )
        if options.journal is not None:
            options.journal.write(sample)
        if on_sample is not None:
            on_sample(sample)
        return sample

    try:
        plan = [(spec, case, r) for spec in models for case in suite.cases for r in range(repeats)]
        if on_sample is not None:
            for sample in restored.values():
                on_sample(sample)
        async with asyncio.TaskGroup() as group:
            tasks = {
                (spec.label, case.id, r): group.create_task(one(spec, case, r))
                for spec, case, r in plan
                if (spec.label, case.id, r) not in restored
            }
    except ExceptionGroup as eg:
        # A fatal provider error or a cache miss in replay mode stops the run. Surface
        # that one error rather than a group of identical ones; anything else is a bug
        # and keeps its full traceback.
        _, unexpected = eg.split(YardstickError)
        if unexpected is None:
            raise _first_leaf(eg) from None
        raise
    finally:
        closers = [p.aclose() for p in providers.values()]
        if judge_provider is not None:
            closers.append(judge_provider.aclose())
        await asyncio.gather(*closers)

    return RunResult(
        yardstick_version=__version__,
        suite=suite.name,
        suite_path=str(suite.path) if suite.path else "",
        suite_hash=suite.source_hash,
        started_at=started,
        finished_at=datetime.now(UTC),
        repeats=repeats,
        seed=suite.seed,
        interval=suite.interval,
        models=model_infos,
        judge=judge_info,
        scorers=[ScorerInfo(name=s.name, type=s.type, weight=s.weight) for s in suite.scorers],
        cases=[CaseInfo(id=c.id, tags=c.tags) for c in suite.cases],
        samples=[
            restored[key] if key in restored else tasks[key].result()
            for key in ((spec.label, case.id, r) for spec, case, r in plan)
        ],
        pricing={
            m.model: options.pricing[m.model]
            for m in [*models, *([judge_spec] if judge_spec else [])]
            if m.model in options.pricing
        },
    )
