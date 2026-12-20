import json
import random

import httpx
import pytest

from yardstick.errors import ProviderError
from yardstick.providers.base import Request
from yardstick.providers.openai_compat import OpenAICompatProvider
from yardstick.retry import RetryPolicy
from yardstick.spec import ModelSpec

OK_BODY = {
    "model": "llama3.1:8b",
    "choices": [{"message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 7, "completion_tokens": 2},
}


class Script:
    """A fake transport that replays a list of responses and records what was sent."""

    def __init__(self, *responses: httpx.Response | Exception) -> None:
        self.responses = list(responses)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class Sleeps:
    def __init__(self):
        self.delays: list[float] = []

    async def __call__(self, delay: float) -> None:
        self.delays.append(delay)


def openai(script, sleeps=None, max_retries=3, **spec):
    model = ModelSpec(provider="openai", model="llama3.1:8b", max_retries=max_retries, **spec)
    return OpenAICompatProvider(
        model,
        transport=httpx.MockTransport(script),
        sleep=sleeps or Sleeps(),
        rng=random.Random(0),
    )


REQ = Request(model="llama3.1:8b", prompt="Say hi", system="Be brief", params={"temperature": 0})


async def test_openai_request_shape_and_parsing():
    script = Script(httpx.Response(200, json=OK_BODY))
    provider = openai(script, base_url="http://localhost:11434/v1/")
    completion = await provider.complete(REQ)
    await provider.aclose()

    sent = script.requests[0]
    assert str(sent.url) == "http://localhost:11434/v1/chat/completions"
    body = json.loads(sent.content)
    assert body["messages"] == [
        {"role": "system", "content": "Be brief"},
        {"role": "user", "content": "Say hi"},
    ]
    assert body["temperature"] == 0
    assert completion.text == "hi"
    assert (completion.input_tokens, completion.output_tokens) == (7, 2)
    assert completion.stop_reason == "stop"
    assert provider.cache_identity == "openai:http://localhost:11434/v1"


async def test_retries_rate_limits_then_succeeds():
    sleeps = Sleeps()
    script = Script(
        httpx.Response(429, text="slow down"),
        httpx.Response(503, text="overloaded"),
        httpx.Response(200, json=OK_BODY),
    )
    completion = await openai(script, sleeps).complete(REQ)
    assert completion.text == "hi"
    assert len(script.requests) == 3
    assert len(sleeps.delays) == 2


async def test_backoff_is_jittered_and_capped():
    policy = RetryPolicy(base_delay_s=1.0, max_delay_s=8.0)
    rng = random.Random(42)
    for attempt in range(8):
        cap = min(8.0, 2.0**attempt)
        delays = [policy.delay(attempt, rng) for _ in range(200)]
        assert all(0 <= d <= cap for d in delays)
        assert len(set(delays)) > 150  # jittered, not a fixed schedule


async def test_retry_after_header_is_honoured():
    sleeps = Sleeps()
    script = Script(
        httpx.Response(429, headers={"retry-after": "7"}, text="limit"),
        httpx.Response(200, json=OK_BODY),
    )
    await openai(script, sleeps).complete(REQ)
    assert sleeps.delays == [7.0]


async def test_gives_up_after_max_retries():
    sleeps = Sleeps()
    script = Script(*[httpx.Response(500, text="boom") for _ in range(3)])
    with pytest.raises(ProviderError) as info:
        await openai(script, sleeps, max_retries=2).complete(REQ)
    assert info.value.status == 500
    assert len(script.requests) == 3
    assert len(sleeps.delays) == 2


async def test_connection_errors_are_retried():
    script = Script(httpx.ConnectError("refused"), httpx.Response(200, json=OK_BODY))
    assert (await openai(script).complete(REQ)).text == "hi"


async def test_client_errors_are_not_retried():
    script = Script(httpx.Response(400, text="context length exceeded"))
    with pytest.raises(ProviderError) as info:
        await openai(script).complete(REQ)
    assert len(script.requests) == 1
    assert not info.value.fatal
    assert "context length" in str(info.value)


async def test_auth_failure_is_fatal():
    script = Script(httpx.Response(401, text="bad key"))
    with pytest.raises(ProviderError) as info:
        await openai(script).complete(REQ)
    assert info.value.fatal


async def test_malformed_body_is_an_error():
    script = Script(httpx.Response(200, json={"choices": []}))
    with pytest.raises(ProviderError, match="no choices"):
        await openai(script).complete(REQ)


def test_missing_named_api_key_fails_fast(monkeypatch):
    monkeypatch.delenv("MY_KEY", raising=False)
    with pytest.raises(ProviderError, match="MY_KEY"):
        OpenAICompatProvider(ModelSpec(provider="openai", model="m", api_key_env="MY_KEY"))


@pytest.mark.parametrize(
    ("base_url", "api_key_env", "expected"),
    [
        (None, None, "Bearer sk-openai"),
        ("https://inference.example.net/v1", None, None),
        ("https://inference.example.net/v1", "EXAMPLE_KEY", "Bearer ex-key"),
        ("http://localhost:11434/v1", None, None),
    ],
)
async def test_openai_key_only_goes_to_openai_unless_named(
    monkeypatch, base_url, api_key_env, expected
):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
    monkeypatch.setenv("EXAMPLE_KEY", "ex-key")
    script = Script(httpx.Response(200, json=OK_BODY))
    provider = openai(script, base_url=base_url, api_key_env=api_key_env)
    await provider.complete(REQ)
    await provider.aclose()
    assert script.requests[0].headers.get("authorization") == expected
