import asyncio

import pytest

from tests.factories import make_run
from yardstick.cache import ResponseCache
from yardstick.errors import CacheMissError, ProviderError, SuiteError
from yardstick.pricing import load_pricing
from yardstick.providers.base import Completion
from yardstick.results import Sample, load_run, save_run
from yardstick.runner import RunOptions, Slots, run_suite
from yardstick.spec import Thresholds
from yardstick.suite import load_suite
from yardstick.summary import summarize, threshold_misses


async def test_end_to_end_with_the_fake_provider(suite_path, tmp_path):
    suite = load_suite(suite_path)
    seen: list[Sample] = []
    run = await run_suite(suite, RunOptions(pricing=load_pricing()), on_sample=seen.append)
    assert len(run.samples) == len(seen) == 2 * 3 * 4
    assert run.simulated
    assert run.pricing["claude-sonnet-5-5"].input == 2.0
    assert [(s.model, s.case, s.repeat) for s in run.samples[:5]] == [
        ("steady", "small", 0), ("steady", "small", 1), ("steady", "small", 2),
        ("steady", "small", 3), ("steady", "large", 0),
    ]  # fmt: skip

    steady, shaky = summarize(run, resamples=500)
    assert steady.score is not None
    assert steady.score.estimate == 1.0
    assert steady.flaky_cases == []
    assert steady.cost_usd is not None
    assert steady.cost_usd > 0
    assert steady.judge_input_tokens > 0
    assert shaky.flaky_cases == ["large"]
    large = next(c for c in shaky.per_case if c.case == "large")
    assert 0 < large.passes < 4

    path = tmp_path / "run.json"
    save_run(run, path, summary=[s.model_dump(mode="json") for s in summarize(run)])
    assert load_run(path).samples == run.samples


async def test_concurrency_limit_is_respected(suite_path):
    in_flight = peak = 0

    class Slow:
        name = "slow"
        cache_identity = "slow"
        cacheable = False

        async def complete(self, request):
            nonlocal in_flight, peak
            in_flight += 1
            peak = max(peak, in_flight)
            await asyncio.sleep(0.01)
            in_flight -= 1
            return Completion("4", 1, 1, 0.01)

        async def aclose(self):
            pass

    suite = load_suite(suite_path)
    await run_suite(suite, RunOptions(concurrency=3), provider_factory=lambda spec, **_: Slow())
    assert peak == 3


async def test_slots_serve_judge_calls_before_waiting_model_calls():
    slots = Slots(1)
    order = []

    async def use(name, priority):
        async with slots(priority):
            order.append(name)
            await asyncio.sleep(0)

    async with slots(1):
        tasks = [asyncio.create_task(use(n, p)) for n, p in [("m1", 1), ("m2", 1), ("j", 0)]]
        await asyncio.sleep(0)
    await asyncio.gather(*tasks)
    assert order == ["j", "m1", "m2"]


async def test_slots_survive_cancelled_waiters():
    slots = Slots(1)
    async with slots(1):
        waiting = asyncio.create_task(slots(1).__aenter__())
        await asyncio.sleep(0)
        waiting.cancel()
        await asyncio.gather(waiting, return_exceptions=True)
    # The cancelled waiter neither took the slot nor blocks the next caller.
    async with asyncio.timeout(1), slots(1):
        pass

    entered = []

    async def holder(name):
        async with slots(1):
            entered.append(name)

    async with slots(1):
        handed = asyncio.create_task(holder("handed"))
        after = asyncio.create_task(holder("after"))
        await asyncio.sleep(0)
    handed.cancel()  # granted the slot on release, cancelled before it could run
    await asyncio.gather(handed, after, return_exceptions=True)
    assert entered == ["after"]
    async with asyncio.timeout(1), slots(1):
        pass


async def test_samples_finish_while_answers_are_still_coming_in(suite_path):
    calls = []

    class Recording:
        name = cache_identity = "r"
        cacheable = False

        async def complete(self, request):
            is_model = request.system == "Answer with a number only."
            calls.append("model" if is_model else "judge")
            await asyncio.sleep(0.001)
            if is_model:
                return Completion("4", 1, 1, 0.1)
            return Completion('{"reasoning": "ok", "score": 5}', 1, 1, 0.1)

        async def aclose(self):
            pass

    suite = load_suite(suite_path)
    await run_suite(
        suite,
        RunOptions(models=["steady"], concurrency=1),
        provider_factory=lambda spec, **_: Recording(),
    )
    # Each judge call goes ahead of the model calls still waiting, instead of queueing
    # behind all twelve of them. With one slot, a judge call is enqueued while the next
    # model call holds it, hence pairs.
    assert calls == ["model", "model", "judge", "judge"] * 6


async def test_transient_errors_are_recorded_per_sample(suite_path):
    class Unreliable:
        name = cache_identity = "u"
        cacheable = False

        async def complete(self, request):
            if request.system != "Answer with a number only.":
                return Completion('{"reasoning": "fine", "score": 5}', 1, 1, 0.1)
            if "1200" in request.prompt:
                raise ProviderError("HTTP 500: boom", status=500)
            return Completion("4", 1, 1, 0.1)

        async def aclose(self):
            pass

    suite = load_suite(suite_path)
    run = await run_suite(
        suite, RunOptions(models=["steady"]), provider_factory=lambda spec, **_: Unreliable()
    )
    failed = [s for s in run.samples if s.error]
    assert {s.case for s in failed} == {"large"}
    assert all(s.score is None for s in failed)
    (summary,) = summarize(run, resamples=200)
    assert summary.errors == 4
    assert summary.cases == 2


async def test_fatal_error_stops_the_run_and_closes_providers(suite_path):
    closed = []

    class Locked:
        name = cache_identity = "l"
        cacheable = False

        async def complete(self, request):
            raise ProviderError("HTTP 401: bad key", status=401, fatal=True)

        async def aclose(self):
            closed.append(True)

    with pytest.raises(ProviderError, match="bad key"):
        await run_suite(load_suite(suite_path), provider_factory=lambda spec, **_: Locked())
    assert len(closed) == 3  # two models and the judge


async def test_rerun_is_served_from_cache_and_replay_mode_needs_it(suite_path, tmp_path):
    calls = 0

    class Real:
        name = "real"
        cache_identity = "real:test"
        cacheable = True

        async def complete(self, request):
            nonlocal calls
            calls += 1
            return Completion(f"answer {request.sample}", 1, 1, 0.2)

        async def aclose(self):
            pass

    suite = load_suite(suite_path)
    options = RunOptions(models=["steady"], repeats=2, cache=ResponseCache(tmp_path / "c"))
    await run_suite(suite, options, provider_factory=lambda spec, **_: Real())
    first = calls
    options.cache = ResponseCache(tmp_path / "c", mode="only")
    rerun = await run_suite(suite, options, provider_factory=lambda spec, **_: Real())
    assert calls == first
    assert all(s.cached for s in rerun.samples)

    with pytest.raises(CacheMissError):
        await run_suite(
            suite,
            RunOptions(models=["steady"], repeats=3, cache=ResponseCache(tmp_path / "c", "only")),
            provider_factory=lambda spec, **_: Real(),
        )


async def test_the_suite_interval_method_is_recorded_and_used(suite_path):
    text = suite_path.read_text(encoding="utf-8") + "interval: percentile\n"
    suite_path.write_text(text, encoding="utf-8")
    run = await run_suite(load_suite(suite_path), RunOptions(repeats=1))
    assert run.interval == "percentile"
    steady, _ = summarize(run, resamples=200)
    assert steady.score is not None
    assert steady.score.method == "percentile"
    run.interval = "auto"
    steady, _ = summarize(run, resamples=200)
    assert steady.score is not None
    assert steady.score.method == "t"  # 3 cases


async def test_fake_flag_swaps_providers(suite_path):
    text = suite_path.read_text(encoding="utf-8").replace("provider: fake", "provider: anthropic")
    suite_path.write_text(text, encoding="utf-8")
    run = await run_suite(load_suite(suite_path), RunOptions(fake=True, repeats=1))
    assert {m.provider for m in run.models} == {"fake"}
    assert run.judge is not None
    assert run.judge.provider == "fake"


async def test_unknown_model_filter_and_missing_fake_section(suite_path):
    suite = load_suite(suite_path)
    with pytest.raises(SuiteError, match="no model with id nope"):
        await run_suite(suite, RunOptions(models=["nope"]))
    text = suite_path.read_text(encoding="utf-8").replace("fake:\n  responses: fake.yaml\n", "")
    suite_path.write_text(text, encoding="utf-8")
    with pytest.raises(SuiteError, match="--fake needs"):
        await run_suite(load_suite(suite_path), RunOptions(fake=True))


async def test_template_errors_surface_before_any_call(suite_path):
    text = suite_path.read_text(encoding="utf-8").replace("vars: {a: -5, b: 3}", "vars: {a: -5}")
    suite_path.write_text(text, encoding="utf-8")

    def factory(spec, **_):
        raise AssertionError("providers should not even be built")

    with pytest.raises(SuiteError, match="case 'neg'"):
        await run_suite(load_suite(suite_path), provider_factory=factory)


def test_threshold_misses_on_the_estimate_or_the_lower_bound():
    run = make_run({"m": {f"c{i}": [1.0 if i < 8 else 0.0] for i in range(10)}})
    (summary,) = summarize(run, resamples=200)
    assert threshold_misses(summary, Thresholds(score=0.8, pass_rate=0.8)) == []
    assert threshold_misses(summary, Thresholds(pass_rate=0.85)) == [
        "m: pass rate 0.800 is below 0.85"
    ]
    lower = threshold_misses(summary, Thresholds(score=0.5, bound="lower"))
    assert len(lower) == 1
    assert lower[0].startswith("m: score lower bound 0.4")
    summary.score = None
    assert threshold_misses(summary, Thresholds(score=0.5)) == [
        "m: no scored cases to check the score against"
    ]
