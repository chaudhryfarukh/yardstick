import json

import anthropic
import httpx2
import pytest

from yardstick.errors import ProviderError
from yardstick.providers.base import Request
from yardstick.providers.claude import ClaudeProvider
from yardstick.spec import ModelSpec


def claude_client(handler):
    return anthropic.AsyncAnthropic(
        api_key="test-key",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
        max_retries=0,
    )


CLAUDE_REPLY = {
    "id": "msg_01",
    "type": "message",
    "role": "assistant",
    "model": "claude-sonnet-5-5",
    "content": [
        {"type": "thinking", "thinking": "", "signature": "sig"},
        {"type": "text", "text": "مرحبا"},
        {"type": "text", "text": " world"},
    ],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 12, "output_tokens": 5},
}


async def test_claude_request_and_response():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx2.Response(200, json=CLAUDE_REPLY)

    spec = ModelSpec(provider="anthropic", model="claude-sonnet-5-5")
    provider = ClaudeProvider(spec, client=claude_client(handler))
    completion = await provider.complete(
        Request(
            model="claude-sonnet-5-5",
            prompt="Translate",
            system="You translate.",
            params={"max_tokens": 512, "effort": "low"},
        )
    )
    body = json.loads(seen[0].content)
    assert seen[0].url.path == "/v1/messages"
    assert body["model"] == "claude-sonnet-5-5"
    assert body["max_tokens"] == 512
    assert body["system"] == "You translate."
    assert body["output_config"] == {"effort": "low"}
    assert "temperature" not in body
    assert "thinking" not in body
    assert completion.text == "مرحبا world"
    assert (completion.input_tokens, completion.output_tokens) == (12, 5)
    assert completion.served_model == "claude-sonnet-5-5"


async def test_claude_rejects_sampling_parameters_before_calling():
    def handler(request):
        raise AssertionError("should not be called")

    provider = ClaudeProvider(
        ModelSpec(provider="anthropic", model="claude-sonnet-5-5"), client=claude_client(handler)
    )
    with pytest.raises(ProviderError, match="temperature") as info:
        await provider.complete(Request(model="m", prompt="p", params={"temperature": 0}))
    assert info.value.fatal


async def test_claude_auth_error_is_fatal_and_rate_limit_is_not():
    statuses = iter([401, 429])

    def handler(request):
        status = next(statuses)
        error = {"type": "error", "error": {"type": "x", "message": f"status {status}"}}
        return httpx2.Response(status, json=error)

    provider = ClaudeProvider(
        ModelSpec(provider="anthropic", model="claude-sonnet-5-5"), client=claude_client(handler)
    )
    with pytest.raises(ProviderError) as auth:
        await provider.complete(Request(model="m", prompt="p"))
    assert auth.value.fatal
    with pytest.raises(ProviderError) as limited:
        await provider.complete(Request(model="m", prompt="p"))
    assert limited.value.status == 429
    assert not limited.value.fatal


async def test_claude_refusal_fallback_uses_the_beta_and_records_the_serving_model():
    seen = []

    def handler(request):
        seen.append(request)
        reply = {**CLAUDE_REPLY, "model": "claude-sonnet-5"}
        return httpx2.Response(200, json=reply)

    spec = ModelSpec(provider="anthropic", model="claude-sonnet-5-5", refusal_fallback=True)
    provider = ClaudeProvider(spec, client=claude_client(handler))
    completion = await provider.complete(Request(model="claude-sonnet-5-5", prompt="p"))
    assert json.loads(seen[0].content)["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in seen[0].headers["anthropic-beta"]
    assert completion.served_model == "claude-sonnet-5"
