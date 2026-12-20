from typing import Annotated

from pydantic import Field

from yardstick.scorers.base import BaseScorer, ScoreResult, ScoringContext
from yardstick.scorers.code import CodeExecution
from yardstick.scorers.judge import Groundedness, PairwiseJudge, PointwiseJudge
from yardstick.scorers.structured import JsonFields, JsonSchema, Numeric
from yardstick.scorers.text import Contains, ExactMatch, RegexMatch

Scorer = Annotated[
    ExactMatch
    | Contains
    | RegexMatch
    | JsonSchema
    | JsonFields
    | Numeric
    | CodeExecution
    | PointwiseJudge
    | PairwiseJudge
    | Groundedness,
    Field(discriminator="type"),
]

__all__ = ["BaseScorer", "ScoreResult", "Scorer", "ScoringContext"]
