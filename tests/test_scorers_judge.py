import json

import pytest
from pydantic import ValidationError

from tests.conftest import make_ctx, score
from yardstick.errors import ProviderError
from yardstick.providers.base import Completion
from yardstick.scorers.judge import (
    PAIRWISE_SYSTEM,
    POINTWISE_SYSTEM,
    Groundedness,
    PairwiseJudge,
    PointwiseJudge,
    extract_section,
)


class ScriptedJudge:
    """Answers judge calls from a function of the prompt, and records every call."""

    def __init__(self, answer):
        self.answer = answer
        self.calls: list[tuple[str, str, int]] = []

    async def __call__(self, system: str, prompt: str, sample: int) -> Completion:
        self.calls.append((system, prompt, sample))
        reply = self.answer(prompt, len(self.calls) - 1)
        text = reply if isinstance(reply, str) else json.dumps(reply)
        return Completion(text, input_tokens=100, output_tokens=20, latency_s=0.5)


RUBRIC = "Is the translation faithful and fluent?"


async def test_pointwise_normalises_score_and_applies_threshold():
    judge = ScriptedJudge(lambda p, i: {"reasoning": "Accurate, one awkward phrase.", "score": 4})
    scorer = PointwiseJudge(type="judge", rubric=RUBRIC)
    ctx = make_ctx({"reference": "Good morning"}, task="Translate: صباح الخير", judge=judge)
    result = await score(scorer, "Good morning!", ctx)
    assert result.value == pytest.approx(0.75)
    assert result.passed  # 4 of 5 is the default bar
    assert result.judge_input_tokens == 100
    system, prompt, _ = judge.calls[0]
    assert system == POINTWISE_SYSTEM
    assert extract_section(prompt, "reference") == "Good morning"
    assert extract_section(prompt, "response") == "Good morning!"
    assert extract_section(prompt, "task") == "Translate: صباح الخير"


async def test_pointwise_samples_are_independent_and_recorded():
    scores = iter([5, 3, 4])
    judge = ScriptedJudge(lambda p, i: {"reasoning": "r", "score": next(scores)})
    scorer = PointwiseJudge(type="judge", rubric=RUBRIC, samples=3)
    result = await score(scorer, "x", make_ctx(repeat=2, judge=judge))
    assert sorted(result.meta["judge_scores"]) == [3, 4, 5]
    assert result.value == pytest.approx(0.75)
    assert sorted(call[2] for call in judge.calls) == [20, 21, 22]
    assert result.judge_output_tokens == 60


@pytest.mark.parametrize(
    "reply",
    ["I'd give it a 4.", {"reasoning": "fine"}, {"score": 7}, {"score": 3.5}, {"score": True}],
)
async def test_pointwise_unusable_reply_is_a_scorer_error(reply):
    judge = ScriptedJudge(lambda p, i: reply)
    result = await score(PointwiseJudge(type="judge", rubric=RUBRIC), "x", make_ctx(judge=judge))
    assert result.error is not None
    assert result.value is None
    assert result.judge_input_tokens == 100  # we still paid for it


def test_pointwise_pass_threshold_defaults_scale_with_the_scale():
    assert PointwiseJudge(type="judge", rubric="r").pass_at == 4
    assert PointwiseJudge(type="judge", rubric="r", scale=10).pass_at == 8
    assert PointwiseJudge(type="judge", rubric="r", scale=2).pass_at == 2
    with pytest.raises(ValidationError, match="pass_at"):
        PointwiseJudge(type="judge", rubric="r", pass_at=6)


async def test_judge_transport_failure_is_recorded_but_fatal_errors_propagate():
    async def flaky(system, prompt, sample):
        raise ProviderError("HTTP 503: overloaded", status=503)

    result = await score(PointwiseJudge(type="judge", rubric=RUBRIC), "x", make_ctx(judge=flaky))
    assert result.error == "judge call failed: HTTP 503: overloaded"

    async def bad_key(system, prompt, sample):
        raise ProviderError("bad key", fatal=True)

    with pytest.raises(ProviderError, match="bad key"):
        await PointwiseJudge(type="judge", rubric=RUBRIC).score("x", make_ctx(judge=bad_key))


def _picks(first_call, second_call):
    return ScriptedJudge(lambda p, i: {"reasoning": "r", "winner": [first_call, second_call][i]})


@pytest.mark.parametrize(
    ("verdicts", "value", "consistent"),
    [
        (("A", "B"), 1.0, True),  # response preferred in both orders
        (("B", "A"), 0.0, True),  # reference preferred in both orders
        (("tie", "tie"), 0.5, True),
        (("A", "A"), 0.5, False),  # always picks the first slot: position bias
        (("B", "B"), 0.5, False),  # always picks the second slot
        (("A", "tie"), 0.5, False),
    ],
)
async def test_pairwise_order_swap(verdicts, value, consistent):
    judge = _picks(*verdicts)
    scorer = PairwiseJudge(type="pairwise", rubric=RUBRIC)
    result = await score(scorer, "candidate", make_ctx({"reference": "gold"}, judge=judge))
    assert result.value == value
    assert result.meta["position_consistent"] is consistent
    assert result.meta["verdicts"] == list(verdicts)
    first, second = (call[1] for call in judge.calls)
    assert extract_section(first, "response_a") == "candidate"
    assert extract_section(second, "response_a") == "gold"
    assert all(call[0] == PAIRWISE_SYSTEM for call in judge.calls)


async def test_pairwise_without_swap_trusts_a_single_verdict():
    judge = ScriptedJudge(lambda p, i: {"reasoning": "r", "winner": "A"})
    scorer = PairwiseJudge(type="pairwise", rubric=RUBRIC, swap=False)
    result = await score(scorer, "candidate", make_ctx({"reference": "gold"}, judge=judge))
    assert result.value == 1.0
    assert result.meta["position_consistent"] is None
    assert len(judge.calls) == 1


async def test_pairwise_rejects_unknown_winner_and_skips_without_reference():
    judge = ScriptedJudge(lambda p, i: {"winner": "C"})
    scorer = PairwiseJudge(type="pairwise", rubric=RUBRIC)
    result = await score(scorer, "x", make_ctx({"reference": "y"}, judge=judge))
    assert result.error is not None
    assert await scorer.score("x", make_ctx({}, judge=judge)) is None


async def test_groundedness_counts_unsupported_claims():
    reply = {
        "claims": [
            {"claim": "Vendor is Acme", "supported": True},
            {"claim": "Total is 1,250 SAR", "supported": True},
            {"claim": "Due on 1 April", "supported": False},
        ]
    }
    judge = ScriptedJudge(lambda p, i: reply)
    ctx = make_ctx(vars={"context": "Acme invoice, total 1,250 SAR"}, judge=judge)
    result = await score(Groundedness(type="groundedness"), '{"due": "2024-04-01"}', ctx)
    assert result.value == pytest.approx(2 / 3)
    assert not result.passed
    assert "Due on 1 April" in result.detail
    assert extract_section(judge.calls[0][1], "context") == "Acme invoice, total 1,250 SAR"


async def test_groundedness_with_no_claims_and_without_context():
    judge = ScriptedJudge(lambda p, i: {"claims": []})
    scorer = Groundedness(type="groundedness")
    result = await score(scorer, "Not stated.", make_ctx(vars={"context": "c"}, judge=judge))
    assert result.passed
    assert await scorer.score("x", make_ctx(judge=judge)) is None


async def test_groundedness_rejects_malformed_claims():
    judge = ScriptedJudge(lambda p, i: {"claims": [{"claim": "x", "supported": "yes"}]})
    result = await score(
        Groundedness(type="groundedness"), "x", make_ctx(vars={"context": "c"}, judge=judge)
    )
    assert result.error is not None
