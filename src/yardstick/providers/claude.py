"""Claude through the official Anthropic SDK.

Retries are left to the SDK (it backs off on 429/5xx and honours retry-after), with
`max_retries` from the model spec. Wrapping it in a second retry loop would multiply the
attempts and the wait.
"""

from __future__ import annotations

import os
import time
from typing import Any, Literal, cast

import anthropic
from anthropic import Omit, omit
from anthropic.types import MessageParam, OutputConfigParam
from anthropic.types.beta import BetaMessageParam, BetaOutputConfigParam

from yardstick.errors import ProviderError
from yardstick.providers.base import Completion, Request
from yardstick.spec import ModelSpec

DEFAULT_MAX_TOKENS = 16_000
Effort = Literal["low", "medium", "high", "xhigh", "max"]
_EFFORTS = frozenset({"low", "medium", "high", "xhigh", "max"})
_SUPPORTED_PARAMS = frozenset({"max_tokens", "effort"})
_FALLBACK_BETA = "server-side-fallback-2026-07-01"


class ClaudeProvider:
    name = "anthropic"
    cacheable = True

    def __init__(self, spec: ModelSpec, *, client: anthropic.AsyncAnthropic | None = None) -> None:
        self.cache_identity = f"anthropic:{spec.base_url or 'default'}"
        self._fallback = spec.refusal_fallback
        if client is None:
            api_key = None
            if spec.api_key_env:
                api_key = os.environ.get(spec.api_key_env)
                if not api_key:
                    raise ProviderError(
                        f"environment variable {spec.api_key_env} is not set", fatal=True
                    )
            # With no explicit key the SDK resolves ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN
            # or an `ant auth login` profile, in that order.
            client = anthropic.AsyncAnthropic(
                api_key=api_key,
                base_url=spec.base_url,
                timeout=spec.timeout_s,
                max_retries=spec.max_retries,
            )
        self._client = client

    async def complete(self, request: Request) -> Completion:
        params = dict(request.params)
        unsupported = sorted(set(params) - _SUPPORTED_PARAMS)
        if unsupported:
            raise ProviderError(
                f"anthropic does not accept {', '.join(unsupported)}; current Claude models "
                "take no sampling parameters, use 'effort' and 'max_tokens'",
                fatal=True,
            )
        effort = params.get("effort")
        if effort is not None and effort not in _EFFORTS:
            raise ProviderError(f"effort must be one of {sorted(_EFFORTS)}", fatal=True)
        max_tokens = int(params.get("max_tokens", DEFAULT_MAX_TOKENS))

        started = time.perf_counter()
        try:
            if self._fallback:
                result = await self._create_with_fallback(request, max_tokens, effort)
            else:
                result = await self._create(request, max_tokens, effort)
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as exc:
            raise ProviderError(
                f"anthropic rejected the credentials: {exc.message}",
                status=exc.status_code,
                fatal=True,
            ) from exc
        except anthropic.NotFoundError as exc:
            raise ProviderError(
                f"unknown model {request.model!r}: {exc.message}", status=404, fatal=True
            ) from exc
        except anthropic.APIStatusError as exc:
            raise ProviderError(
                f"HTTP {exc.status_code}: {exc.message}", status=exc.status_code
            ) from exc
        except anthropic.APIConnectionError as exc:
            raise ProviderError(f"connection failed: {exc}") from exc
        text, input_tokens, output_tokens, stop_reason, served = result

        # A refusal comes back as stop_reason "refusal" with no text. It is scored as the
        # model's output (and counted in the report), not treated as an infrastructure error.
        return Completion(
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_s=time.perf_counter() - started,
            stop_reason=stop_reason,
            served_model=served,
        )

    async def _create(
        self, request: Request, max_tokens: int, effort: Any
    ) -> tuple[str, int, int, str | None, str]:
        output_config: OutputConfigParam | Omit = (
            {"effort": cast(Effort, effort)} if effort else omit
        )
        messages: list[MessageParam] = [{"role": "user", "content": request.prompt}]
        message = await self._client.messages.create(
            model=request.model,
            max_tokens=max_tokens,
            system=request.system or omit,
            output_config=output_config,
            messages=messages,
        )
        # Thinking blocks are skipped: scorers grade the answer, not the reasoning.
        text = "".join(b.text for b in message.content if b.type == "text")
        usage = message.usage
        return text, usage.input_tokens, usage.output_tokens, message.stop_reason, message.model

    async def _create_with_fallback(
        self, request: Request, max_tokens: int, effort: Any
    ) -> tuple[str, int, int, str | None, str]:
        output_config: BetaOutputConfigParam | Omit = (
            {"effort": cast(Effort, effort)} if effort else omit
        )
        messages: list[BetaMessageParam] = [{"role": "user", "content": request.prompt}]
        message = await self._client.beta.messages.create(
            model=request.model,
            max_tokens=max_tokens,
            system=request.system or omit,
            output_config=output_config,
            messages=messages,
            betas=[_FALLBACK_BETA],
            fallbacks="default",
        )
        text = "".join(b.text for b in message.content if b.type == "text")
        usage = message.usage
        # message.model names the model that actually answered, which is the point of
        # recording it: with fallbacks on it can differ from the one requested.
        return text, usage.input_tokens, usage.output_tokens, message.stop_reason, message.model

    async def aclose(self) -> None:
        await self._client.close()
