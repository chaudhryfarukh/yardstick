import asyncio
import textwrap

import pytest

from yardstick.cache import ResponseCache
from yardstick.errors import CacheMissError, ProviderError, SuiteError
from yardstick.pricing import load_pricing
from yardstick.providers.base import Completion
from yardstick.results import Sample, load_run, save_run
from yardstick.runner import RunOptions, run_suite
from yardstick.suite import load_suite
from yardstick.summary import summarize

SUITE = """
name: arithmetic
prompt:
  system: Answer with a number only.
  template: "What is {{ a }} + {{ b }}?"
models:
  - id: steady
    provider: fake
    model: claude-sonnet-5-5
  - id: shaky
    provider: fake
    model: shaky-model
judge:
  provider: fake
  model: claude-haiku-5-5
repeats: 4
concurrency: 3
fake:
  responses: fake.yaml
scorers:
  - type: numeric
    weight: 3
  - type: judge
    rubric: Is the arithmetic right?
cases:
  - {id: small, vars: {a: 2, b: 2}, expected: {value: 4, reference: "4"}}
  - {id: large, vars: {a: 1200, b: 34}, expected: {value: 1234, reference: "1234"}}
  - {id: neg, vars: {a: -5, b: 3}, expected: {value: -2, reference: "-2"}}
"""

FAKE = """
judge: {noise: 0, position_bias: 0}
rules:
  - match: "2 + 2"
    responses: [{text: "4"}]
  - match: "1200 + 34"
    responses:
      - {text: "1234"}
      - {text: "1243", models: [shaky-model]}
  - match: "-5 + 3"
    responses: [{text: "-2"}]
"""


@pytest.fixture
def suite_path(tmp_path):
    (tmp_path / "suite.yaml").write_text(textwrap.dedent(SUITE), encoding="utf-8")
    (tmp_path / "fake.yaml").write_text(textwrap.dedent(FAKE), encoding="utf-8")
    return tmp_path / "suite.yaml"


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
