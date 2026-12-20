from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class Request:
    model: str
    prompt: str
    system: str | None = None
    params: Mapping[str, Any] = field(default_factory=dict)
    # Which repeat this is. Real providers ignore it; it keeps repeats apart in the
    # cache and lets the fake provider vary deterministically between them.
    sample: int = 0


@dataclass(frozen=True)
class Completion:
    text: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    stop_reason: str | None = None
    served_model: str | None = None


class Provider(Protocol):
    name: str
    # Stable identity for cache keys: provider plus endpoint, without credentials.
    cache_identity: str
    cacheable: bool

    async def complete(self, request: Request) -> Completion: ...

    async def aclose(self) -> None: ...
