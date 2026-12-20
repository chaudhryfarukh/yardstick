"""Any server that speaks the OpenAI chat-completions protocol: OpenAI, Ollama, vLLM,
llama.cpp's server, LiteLLM and friends."""

from __future__ import annotations

import os
import random
import time
from typing import Any

import httpx

from yardstick.errors import ProviderError
from yardstick.providers.base import Completion, Request
from yardstick.retry import RetryPolicy, Sleep, with_retries
from yardstick.spec import ModelSpec

_RETRYABLE = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 529})
# These will fail identically for every request in the run.
_FATAL = frozenset({401, 403, 404})
DEFAULT_BASE_URL = "https://api.openai.com/v1"


def _retry_after(response: httpx.Response) -> float | None:
    value = response.headers.get("retry-after")
    if value is None:
        return None
    try:
        return float(value)
    except ValueError:
        return None  # HTTP-date form; fall back to our own backoff


def _snippet(response: httpx.Response) -> str:
    text = response.text.strip().replace("\n", " ")
    return text[:200]


class OpenAICompatProvider:
    name = "openai"
    cacheable = True

    def __init__(
        self,
        spec: ModelSpec,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Sleep | None = None,
        rng: random.Random | None = None,
        retry: RetryPolicy | None = None,
    ) -> None:
        base_url = (spec.base_url or DEFAULT_BASE_URL).rstrip("/")
        self.cache_identity = f"openai:{base_url}"
        # OPENAI_API_KEY is only a default for OpenAI itself: sending it to whatever
        # base_url a suite names would hand an OpenAI key to a third party.
        key_env = spec.api_key_env or ("OPENAI_API_KEY" if base_url == DEFAULT_BASE_URL else None)
        api_key = os.environ.get(key_env) if key_env else None
        if spec.api_key_env and not api_key:
            raise ProviderError(f"environment variable {spec.api_key_env} is not set", fatal=True)
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.AsyncClient(
            base_url=base_url,
            headers=headers,
            timeout=httpx.Timeout(spec.timeout_s, connect=10.0),
            transport=transport,
        )
        self._retry = retry or RetryPolicy(max_retries=spec.max_retries)
        self._sleep = sleep
        self._rng = rng

    async def complete(self, request: Request) -> Completion:
        messages: list[dict[str, str]] = []
        if request.system:
            messages.append({"role": "system", "content": request.system})
        messages.append({"role": "user", "content": request.prompt})
        body: dict[str, Any] = {**request.params, "model": request.model, "messages": messages}

        started = time.perf_counter()
        kwargs: dict[str, Any] = {"rng": self._rng}
        if self._sleep is not None:
            kwargs["sleep"] = self._sleep
        data = await with_retries(
            lambda: self._post(body), self._retry, what=f"{request.model} call", **kwargs
        )
        latency = time.perf_counter() - started

        choice = data["choices"][0]
        usage = data.get("usage") or {}
        return Completion(
            text=choice["message"].get("content") or "",
            input_tokens=int(usage.get("prompt_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or 0),
            latency_s=latency,
            stop_reason=choice.get("finish_reason"),
            served_model=data.get("model"),
        )

    async def _post(self, body: dict[str, Any]) -> dict[str, Any]:
        try:
            response = await self._client.post("/chat/completions", json=body)
        except httpx.TimeoutException as exc:
            raise ProviderError("request timed out", retryable=True) from exc
        except httpx.TransportError as exc:
            raise ProviderError(f"connection failed: {exc}", retryable=True) from exc

        status = response.status_code
        if status in _RETRYABLE:
            raise ProviderError(
                f"HTTP {status}: {_snippet(response)}",
                status=status,
                retryable=True,
                retry_after=_retry_after(response),
            )
        if status in _FATAL:
            raise ProviderError(f"HTTP {status}: {_snippet(response)}", status=status, fatal=True)
        if status >= 400:
            raise ProviderError(f"HTTP {status}: {_snippet(response)}", status=status)

        try:
            data = response.json()
        except ValueError as exc:
            raise ProviderError("response body is not JSON") from exc
        choices = data.get("choices") if isinstance(data, dict) else None
        if not choices or not isinstance(choices[0].get("message"), dict):
            raise ProviderError("response has no choices[0].message")
        return dict(data)

    async def aclose(self) -> None:
        await self._client.aclose()
