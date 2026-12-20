from typing import Any

from yardstick.scorers.base import BaseScorer, ScoreResult, ScoringContext
from yardstick.spec import Case


def make_ctx(
    expected: dict[str, Any] | None = None,
    vars: dict[str, Any] | None = None,
    task: str = "task",
    repeat: int = 0,
    **kwargs: Any,
) -> ScoringContext:
    case = Case(id="c1", vars=vars or {}, expected=expected or {})
    return ScoringContext(case=case, task=task, repeat=repeat, **kwargs)


async def score(scorer: BaseScorer, output: str, ctx: ScoringContext) -> ScoreResult:
    result = await scorer.score(output, ctx)
    assert result is not None, "scorer unexpectedly returned not-applicable"
    return result
