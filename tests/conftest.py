import textwrap
from typing import Any

import pytest

from yardstick.scorers.base import BaseScorer, ScoreResult, ScoringContext
from yardstick.spec import Case

pytest_plugins = ["pytester"]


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


ARITHMETIC_SUITE = """
name: arithmetic
prompt:
  system: Answer with a number only.
  template: "What is {{ a }} + {{ b }}?"
models:
  - id: steady
    provider: fake
    model: claude-sonnet-5-5
  - id: shaky
    provider: fake
    model: shaky-model
judge:
  provider: fake
  model: claude-haiku-5-5
repeats: 4
concurrency: 3
fake:
  responses: fake.yaml
scorers:
  - type: numeric
    weight: 3
  - type: judge
    rubric: Is the arithmetic right?
cases:
  - {id: small, vars: {a: 2, b: 2}, expected: {value: 4, reference: "4"}}
  - {id: large, vars: {a: 1200, b: 34}, expected: {value: 1234, reference: "1234"}}
  - {id: neg, vars: {a: -5, b: 3}, expected: {value: -2, reference: "-2"}}
"""

ARITHMETIC_FAKE = """
judge: {noise: 0, position_bias: 0}
rules:
  - match: "2 + 2"
    responses: [{text: "4"}]
  - match: "1200 + 34"
    responses:
      - {text: "1234"}
      - {text: "1243", models: [shaky-model]}
  - match: "-5 + 3"
    responses: [{text: "-2"}]
"""


@pytest.fixture
def suite_path(tmp_path):
    """A small two-model suite answered by the fake provider, with a fake judge."""
    (tmp_path / "suite.yaml").write_text(textwrap.dedent(ARITHMETIC_SUITE), encoding="utf-8")
    (tmp_path / "fake.yaml").write_text(textwrap.dedent(ARITHMETIC_FAKE), encoding="utf-8")
    return tmp_path / "suite.yaml"
