from typing import Annotated

from pydantic import Field

from yardstick.scorers.base import BaseScorer, ScoreResult, ScoringContext
from yardstick.scorers.code import CodeExecution
from yardstick.scorers.judge import Groundedness, PairwiseJudge, PointwiseJudge
from yardstick.scorers.overlap import Bleu, ChrF
from yardstick.scorers.refusal import Refusal
from yardstick.scorers.structured import JsonFields, JsonSchema, Numeric
from yardstick.scorers.text import Contains, ExactMatch, RegexMatch

Scorer = Annotated[
    ExactMatch
    | Contains
    | RegexMatch
    | JsonSchema
    | JsonFields
    | Numeric
    | ChrF
    | Bleu
    | CodeExecution
    | PointwiseJudge
    | PairwiseJudge
    | Groundedness
    | Refusal,
    Field(discriminator="type"),
]

__all__ = ["BaseScorer", "ScoreResult", "Scorer", "ScoringContext"]
