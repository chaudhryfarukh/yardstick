import json
from collections import Counter

import pytest

from tests.conftest import make_ctx, score
from yardstick.errors import ProviderError, SuiteError
from yardstick.providers.base import Request
from yardstick.providers.fake import FakeProvider, FakeScript
from yardstick.scorers.judge import (
    GROUNDEDNESS_SYSTEM,
    PairwiseJudge,
    PointwiseJudge,
    groundedness_prompt,
)

SCRIPT = {
    "seed": 3,
    "profiles": {"slow-model": {"base_ms": 2000, "per_token_ms": 0}},
    "rules": [
        {"match": ["capital", "v2"], "responses": [{"text": "PARIS (v2 prompt)"}]},
        {
            "match": "capital",
            "responses": [
                {"text": "Paris", "weight": 3},
                {"text": "Lyon", "weight": 1},
                {"text": "باريس", "models": ["arabic-model"]},
            ],
        },
    ],
}


def provider(**overrides):
    return FakeProvider(FakeScript.model_validate({**SCRIPT, **overrides}))


async def test_deterministic_per_sample_and_weighted():
    fake = provider()
    req = Request(model="m", prompt="What is the capital of France?")
    assert (await fake.complete(req)).text == (await fake.complete(req)).text
    texts = Counter(
        [(await fake.complete(Request(model="m", prompt=req.prompt, sample=i))).text
         for i in range(400)]
    )  # fmt: skip
    assert set(texts) == {"Paris", "Lyon"}
    assert 0.65 < texts["Paris"] / 400 < 0.85


async def test_model_filter_and_rule_order():
    fake = provider()
    arabic = Counter(
        [(await fake.complete(Request(model="arabic-model", prompt="capital?", sample=i))).text
         for i in range(50)]
    )  # fmt: skip
    assert "باريس" in arabic
    v2 = await fake.complete(Request(model="m", prompt="capital? (v2)"))
    assert v2.text == "PARIS (v2 prompt)"


async def test_unmatched_prompt_is_a_recorded_error_not_fatal():
    with pytest.raises(ProviderError, match="no response") as info:
        await provider().complete(Request(model="m", prompt="Tell me a joke"))
    assert not info.value.fatal


async def test_latency_follows_the_profile():
    fake = provider()
    latencies = sorted(
        [(await fake.complete(Request(model="slow-model", prompt="capital", sample=i))).latency_s
         for i in range(201)]
    )  # fmt: skip
    assert 1.8 < latencies[100] < 2.2  # median near the profile's 2s
    assert latencies[-1] <= 6.0
    assert latencies[-1] - latencies[100] > latencies[100] - latencies[0]  # right tail


async def test_realtime_sleeps_for_the_simulated_latency():
    slept: list[float] = []

    async def record(seconds: float) -> None:
        slept.append(seconds)

    fast = FakeProvider(FakeScript.model_validate(SCRIPT), sleep=record)
    await fast.complete(Request(model="slow-model", prompt="capital"))
    assert slept == []
    realtime = FakeProvider(FakeScript.model_validate({**SCRIPT, "realtime": True}), sleep=record)
    completion = await realtime.complete(Request(model="slow-model", prompt="capital"))
    assert slept == [completion.latency_s]


def test_invalid_script_file(tmp_path):
    path = tmp_path / "fake.yaml"
    path.write_text("rules: [{match: x}]", encoding="utf-8")
    with pytest.raises(SuiteError, match="invalid fake script"):
        FakeScript.load(path)
    with pytest.raises(SuiteError, match="not found"):
        FakeScript.load(tmp_path / "missing.yaml")


async def test_pointwise_heuristic_tracks_overlap_with_reference():
    fake = provider(judge={"noise": 0, "position_bias": 0})
    scorer = PointwiseJudge(type="judge", rubric="faithful?")

    async def judge(system, prompt, sample):
        return await fake.complete(Request(model="j", prompt=prompt, system=system, sample=sample))

    good = await score(scorer, "The meeting is on Monday", make_ctx(
        {"reference": "The meeting is on Monday"}, judge=judge))  # fmt: skip
    bad = await score(scorer, "Bananas are yellow", make_ctx(
        {"reference": "The meeting is on Monday"}, judge=judge))  # fmt: skip
    assert good.value == 1.0
    assert bad.value == 0.0


async def test_position_bias_is_caught_by_order_swapping():
    fake = provider(judge={"noise": 0, "position_bias": 1.0})

    async def judge(system, prompt, sample):
        return await fake.complete(Request(model="j", prompt=prompt, system=system, sample=sample))

    result = await score(
        PairwiseJudge(type="pairwise", rubric="r"),
        "short",
        make_ctx({"reference": "a much longer reference answer"}, judge=judge),
    )
    assert result.meta["verdicts"] == ["A", "A"]
    assert result.meta["position_consistent"] is False
    assert result.value == 0.5


async def test_groundedness_heuristic_on_json_output():
    context = "Invoice INV-7 from Acme Trading, dated 15/03/2024. Total due: 1,250.50 SAR."
    output = json.dumps(
        {"vendor": "Acme Trading", "date": "2024-03-15", "total": 1250.5, "due": "2024-04-15"}
    )
    reply = await provider().complete(
        Request(model="j", prompt=groundedness_prompt(context, output), system=GROUNDEDNESS_SYSTEM)
    )
    claims = {c["claim"]: c["supported"] for c in json.loads(reply.text)["claims"]}
    assert claims == {
        "vendor: Acme Trading": True,
        "date: 2024-03-15": True,
        "total: 1250.5": True,
        "due: 2024-04-15": False,
    }


async def test_groundedness_heuristic_knows_symbols_ocr_and_arabic_dates():
    context = "N0RTHW1ND SUPPLY C0.  Date: ٢٠٢٧/٠١/١٥  Office chairs  T0TAL £121.80"
    output = json.dumps(
        {"vendor": "Northwind Supply Co.", "date": "2027-01-15", "currency": "GBP",
         "total": 121.8, "currency_guess": "EUR", "item": "Office chair", "qty": 1, "n": 2}
    )  # fmt: skip
    reply = await provider().complete(
        Request(model="j", prompt=groundedness_prompt(context, output), system=GROUNDEDNESS_SYSTEM)
    )
    claims = {c["claim"]: c["supported"] for c in json.loads(reply.text)["claims"]}
    assert claims == {
        "vendor: Northwind Supply Co.": True,
        "date: 2027-01-15": True,
        "currency: GBP": True,
        "total: 121.8": True,
        "currency_guess: EUR": False,
        "item: Office chair": True,
        "qty: 1": True,
        "n: 2": False,
    }
