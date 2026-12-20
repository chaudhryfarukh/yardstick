"""The two pieces of a suite that every other module needs: who to ask, and what to ask."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

ProviderName = Literal["anthropic", "openai", "fake"]


class ModelSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str | None = None
    provider: ProviderName
    model: str = Field(min_length=1)
    base_url: str | None = None
    api_key_env: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    timeout_s: float = Field(120.0, gt=0)
    max_retries: int = Field(4, ge=0, le=10)
    # Off by default: a server-side fallback answers with a different model, and an
    # eval that silently scores model B under model A's name is measuring the wrong thing.
    refusal_fallback: bool = False

    @property
    def label(self) -> str:
        return self.id or self.model


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    vars: dict[str, Any] = Field(default_factory=dict)
    expected: dict[str, Any] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)
