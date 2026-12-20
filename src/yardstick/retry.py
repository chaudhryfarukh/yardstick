"""Retries with capped exponential backoff and full jitter.

Full jitter (a uniform draw between zero and the exponential cap) rather than a fixed
exponential delay: when a rate limit trips, every in-flight request fails at roughly
the same moment, and without jitter they all come back at the same moment too.
"""

from __future__ import annotations

import asyncio
import logging
import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from yardstick.errors import ProviderError

log = logging.getLogger(__name__)

Sleep = Callable[[float], Awaitable[None]]


@dataclass(frozen=True)
class RetryPolicy:
    max_retries: int = 4
    base_delay_s: float = 0.5
    max_delay_s: float = 30.0
    # A server's Retry-After is honoured as given, up to this ceiling.
    max_retry_after_s: float = 120.0

    def delay(self, attempt: int, rng: random.Random, retry_after: float | None = None) -> float:
        if retry_after is not None:
            return min(max(retry_after, 0.0), self.max_retry_after_s)
        return rng.uniform(0, min(self.max_delay_s, self.base_delay_s * 2**attempt))


async def with_retries[T](
    call: Callable[[], Awaitable[T]],
    policy: RetryPolicy,
    *,
    what: str,
    sleep: Sleep = asyncio.sleep,
    rng: random.Random | None = None,
) -> T:
    rng = rng or random.Random()
    attempt = 0
    while True:
        try:
            return await call()
        except ProviderError as exc:
            if not exc.retryable or attempt >= policy.max_retries:
                raise
            delay = policy.delay(attempt, rng, exc.retry_after)
            attempt += 1
            log.warning(
                "retrying %s in %.1fs (attempt %d of %d): %s",
                what,
                delay,
                attempt,
                policy.max_retries,
                exc,
                extra={"event": "retry", "status": exc.status, "delay_s": round(delay, 3)},
            )
            await sleep(delay)
