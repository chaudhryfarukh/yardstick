from __future__ import annotations

import asyncio
from abc import abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field, model_validator

from yardstick.providers.base import Completion
from yardstick.spec import Case

# (system prompt, user prompt, sample index) -> completion. The runner supplies one that
# goes through the cache and the shared concurrency limit.
JudgeFn = Callable[[str, str, int], Awaitable[Completion]]


class ScoreResult(BaseModel):
    """One scorer's verdict on one output.

    `value` is in [0, 1]. `error` means the scorer itself could not decide (a judge
    returned garbage, the sandbox crashed); such samples are excluded from aggregates and
    reported, never silently counted as a pass or a fail.
    """

    scorer: str
    value: float | None = None
    passed: bool | None = None
    detail: str = ""
    error: str | None = None
    meta: dict[str, Any] = Field(default_factory=dict)
    judge_input_tokens: int = 0
    judge_output_tokens: int = 0


@dataclass
class ScoringContext:
    case: Case
    task: str
    repeat: int
    judge: JudgeFn | None = None
    code_slots: asyncio.Semaphore | None = None


class BaseScorer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: str
    name: str = ""
    weight: float = Field(1.0, gt=0)

    uses_judge: ClassVar[bool] = False

    @property
    def needs_judge(self) -> bool:
        """Whether this scorer, as configured, calls the suite's judge."""
        return self.uses_judge

    @model_validator(mode="after")
    def _default_name(self) -> BaseScorer:
        if not self.name:
            self.name = self.type
        return self

    @abstractmethod
    async def score(self, output: str, ctx: ScoringContext) -> ScoreResult | None:
        """Score one output, or return None when the case has nothing for this scorer
        to check (an expectation key is absent). None is "not applicable", not a pass."""

    def result(self, value: float, passed: bool, detail: str = "", **meta: Any) -> ScoreResult:
        return ScoreResult(scorer=self.name, value=value, passed=passed, detail=detail, meta=meta)

    def failure(self, error: str) -> ScoreResult:
        return ScoreResult(scorer=self.name, error=error)
