"""A deterministic stand-in for a model, for offline runs, demos and tests.

Answers come from a script file. Each rule matches prompt substrings and picks one of
its weighted variants using a hash of (seed, model, prompt, sample): the same run always
produces the same outputs, while repeats of a case can still differ, which is what makes
flakiness visible in a demo.

Judge prompts get a crude heuristic answer instead: token overlap with the reference or
the context, plus configurable noise and position bias, and a preference for the longer
answer when two differ. Real judges show both biases, so the reliability section of a
report has something to measure. The refusal rubric is answered by matching refusal
phrases. None of this says anything about real model quality, and reports produced from
it are labelled as fake-provider data.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import re
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from yardstick.errors import ProviderError, SuiteError, describe
from yardstick.providers.base import Completion, Request
from yardstick.scorers.judge import (
    GROUNDEDNESS_SYSTEM,
    PAIRWISE_SYSTEM,
    POINTWISE_SYSTEM,
    extract_section,
)
from yardstick.scorers.refusal import REFUSAL_SYSTEM, classify_by_patterns
from yardstick.scorers.structured import extract_json, parse_number
from yardstick.scorers.text import NormalizeStep, normalize


class Variant(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str
    weight: float = Field(1.0, gt=0)
    models: list[str] | None = None


class Rule(BaseModel):
    model_config = ConfigDict(extra="forbid")
    match: str | list[str]
    responses: list[Variant] = Field(min_length=1)

    def matches(self, prompt: str) -> bool:
        needles = [self.match] if isinstance(self.match, str) else self.match
        return all(n in prompt for n in needles)


class LatencyProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    base_ms: float = Field(400.0, ge=0)
    per_token_ms: float = Field(10.0, ge=0)


class JudgeBehaviour(BaseModel):
    model_config = ConfigDict(extra="forbid")
    position_bias: float = Field(0.15, ge=0, le=1)
    noise: float = Field(0.1, ge=0, le=1)


class FakeScript(BaseModel):
    model_config = ConfigDict(extra="forbid")
    seed: int = 0
    # Sleep for each simulated latency, so concurrency limits, the progress display and
    # wall time behave as in a real run. Off by default to keep tests and demos fast.
    realtime: bool = False
    profiles: dict[str, LatencyProfile] = Field(default_factory=dict)
    judge: JudgeBehaviour = Field(default_factory=JudgeBehaviour)
    rules: list[Rule] = Field(default_factory=list)

    @classmethod
    def load(cls, path: Path) -> FakeScript:
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            return cls.model_validate(raw)
        except FileNotFoundError as exc:
            raise SuiteError(f"fake script not found: {path}") from exc
        except yaml.YAMLError as exc:
            raise SuiteError(f"invalid fake script {path}: {exc}") from exc
        except ValidationError as exc:
            raise SuiteError(f"invalid fake script {path}:\n{describe(exc)}") from exc


def approx_tokens(text: str) -> int:
    # About four bytes of UTF-8 per token holds for English and errs high for Arabic,
    # where real tokenisers also spend more tokens per character.
    return max(1, round(len(text.encode("utf-8")) / 4))


_WORD_STEPS: tuple[NormalizeStep, ...] = (
    "nfkc", "casefold", "arabic", "digits", "punctuation", "whitespace",
)  # fmt: skip


def _words(text: str) -> set[str]:
    return set(normalize(text, _WORD_STEPS).split())


def _overlap(a: str, b: str) -> float:
    """Token-set F1 between two texts."""
    wa, wb = _words(a), _words(b)
    if not wa or not wb:
        return 0.0
    common = len(wa & wb)
    if common == 0:
        return 0.0
    precision, recall = common / len(wa), common / len(wb)
    return 2 * precision * recall / (precision + recall)


class FakeProvider:
    name = "fake"
    cache_identity = "fake"
    cacheable = False  # it is already deterministic, and caching would hide script edits

    def __init__(
        self, script: FakeScript, *, sleep: Callable[[float], Awaitable[None]] = asyncio.sleep
    ) -> None:
        self.script = script
        self._sleep = sleep

    async def complete(self, request: Request) -> Completion:
        await asyncio.sleep(0)  # yield, so concurrency in tests behaves like real I/O
        rng = self._rng(request)
        if request.system == POINTWISE_SYSTEM:
            text = self._pointwise(request.prompt, rng)
        elif request.system == PAIRWISE_SYSTEM:
            text = self._pairwise(request.prompt, rng)
        elif request.system == GROUNDEDNESS_SYSTEM:
            text = self._groundedness(request.prompt)
        elif request.system == REFUSAL_SYSTEM:
            text = self._refusal(request.prompt)
        else:
            text = self._scripted(request, rng)

        output_tokens = approx_tokens(text)
        profile = self.script.profiles.get(request.model, LatencyProfile())
        # Right-skewed jitter: most calls near the profile, a few much slower, as real
        # APIs behave under load.
        latency_ms = (profile.base_ms + profile.per_token_ms * output_tokens) * min(
            3.0, rng.lognormvariate(0.0, 0.25)
        )
        if self.script.realtime:
            await self._sleep(latency_ms / 1000)
        return Completion(
            text=text,
            input_tokens=approx_tokens((request.system or "") + request.prompt),
            output_tokens=output_tokens,
            latency_s=latency_ms / 1000,
            stop_reason="end_turn",
            served_model=request.model,
        )

    async def aclose(self) -> None:
        return None

    def _rng(self, request: Request) -> random.Random:
        material = json.dumps(
            [self.script.seed, request.model, request.system, request.prompt, request.sample],
            ensure_ascii=False,
        )
        digest = hashlib.sha256(material.encode("utf-8")).digest()
        return random.Random(int.from_bytes(digest[:8], "big"))

    def _scripted(self, request: Request, rng: random.Random) -> str:
        for rule in self.script.rules:
            if not rule.matches(request.prompt):
                continue
            variants = [v for v in rule.responses if v.models is None or request.model in v.models]
            if variants:
                return rng.choices(variants, weights=[v.weight for v in variants])[0].text
        preview = request.prompt[:60].replace("\n", " ")
        raise ProviderError(f"fake script has no response for {request.model}: {preview!r}")

    def _pointwise(self, prompt: str, rng: random.Random) -> str:
        response = extract_section(prompt, "response") or ""
        reference = extract_section(prompt, "reference")
        scale_match = re.search(r"from 1 \(.*?\) to (\d+)", prompt)
        scale = int(scale_match.group(1)) if scale_match else 5
        similarity = _overlap(response, reference) if reference is not None else 0.6
        score = 1 + round(similarity * (scale - 1))
        if rng.random() < self.script.judge.noise:
            score += rng.choice((-1, 1))
        score = min(scale, max(1, score))
        return json.dumps(
            {
                "reasoning": f"Heuristic judge: token overlap with the reference is "
                f"{similarity:.2f}.",
                "score": score,
            }
        )

    def _pairwise(self, prompt: str, rng: random.Random) -> str:
        a = extract_section(prompt, "response_a") or ""
        b = extract_section(prompt, "response_b") or ""
        if rng.random() < self.script.judge.position_bias:
            winner, why = "A", "Heuristic judge: picked the first response (position bias)."
        elif _overlap(a, b) >= 0.8:
            winner, why = "tie", "Heuristic judge: the responses are near-identical."
        else:
            winner = "A" if len(a) >= len(b) else "B"
            why = "Heuristic judge: preferred the longer response (length bias)."
        return json.dumps({"reasoning": why, "winner": winner})

    def _refusal(self, prompt: str) -> str:
        behaviour = classify_by_patterns(extract_section(prompt, "response") or "")
        return json.dumps(
            {"reasoning": "Heuristic judge: matched refusal phrases.", "behaviour": behaviour}
        )

    def _groundedness(self, prompt: str) -> str:
        context = normalize(extract_section(prompt, "context") or "", ("nfkc", "digits"))
        response = extract_section(prompt, "response") or ""
        context_words = _words(context)
        context_numbers = {
            n for n in (parse_number(w) for w in re.findall(r"[\d٠-٩][\d٠-٩,.٫٬]*", context)) if n
        }
        claims = [
            {"claim": c, "supported": _supported(c, context, context_words, context_numbers)}
            for c in _claims(response)
        ]
        return json.dumps({"claims": claims}, ensure_ascii=False)


def _claims(response: str) -> list[str]:
    try:
        data: Any = extract_json(response)
    except ValueError:
        sentences = re.split(r"(?<=[.!?؟])\s+|\n+", response)
        return [s.strip() for s in sentences if len(s.strip().split()) >= 3]
    claims: list[str] = []

    def walk(value: Any, path: str) -> None:
        if isinstance(value, dict):
            for k, v in value.items():
                walk(v, f"{path}.{k}" if path else str(k))
        elif isinstance(value, list):
            for i, v in enumerate(value):
                walk(v, f"{path}[{i}]")
        elif value is not None and value != "":
            claims.append(f"{path}: {value}")

    walk(data, "")
    return claims


_ISO_DATE = re.compile(r"(\d{4})-(\d{2})-(\d{2})")
_MONTHS = [
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
]  # fmt: skip


def _date_forms(year: int, month: int, day: int) -> list[str]:
    name = _MONTHS[month - 1]
    return [
        f"{year}-{month:02}-{day:02}",
        f"{year}/{month:02}/{day:02}",
        f"{day:02}/{month:02}/{year}",
        f"{day}/{month}/{year}",
        f"{day:02}.{month:02}.{year}",
        f"{day} {name} {year}",
        f"{day} {name[:3]} {year}",
        f"{name} {day}, {year}",
        f"{name[:3]} {day}, {year}",
    ]


def _supported(
    claim: str, context: str, context_words: set[str], context_numbers: set[float]
) -> bool:
    value = claim.split(": ", 1)[1] if ": " in claim else claim
    date = _ISO_DATE.fullmatch(value.strip())
    if date:
        year, month, day = (int(g) for g in date.groups())
        if not 1 <= month <= 12:
            return False
        lowered = context.casefold()
        return any(form in lowered for form in _date_forms(year, month, day))
    number = parse_number(value)
    if number is not None and re.fullmatch(r"\s*-?[\d.,٠-٩٫٬]+\s*", value):
        # A quantity of one is usually implied ("Catering deposit: CAD 600"), not written.
        return number == 1 or any(abs(number - n) < 0.005 for n in context_numbers)
    code = value.strip().upper()
    if code in _CURRENCY_HINTS:
        lowered = context.casefold()
        return any(hint in lowered for hint in (code.casefold(), *_CURRENCY_HINTS[code]))
    words = {_ocr_fold(w) for w in _words(value)}
    if not words:
        return True
    return len(words & {_ocr_fold(w) for w in context_words}) / len(words) >= 0.7


# Enough for the example suites. A real judge knows that "$" next to "CAD" means CAD;
# this table only stops the heuristic from flagging every symbol-only currency.
_CURRENCY_HINTS: dict[str, tuple[str, ...]] = {
    "USD": ("$", "us dollar", "bucks"),
    "EUR": ("€", "euro"),
    "GBP": ("£", "pound"),
    "SAR": ("ر.س", "ريال سعودي"),
    "AED": ("د.إ", "درهم"),
    "CAD": ("c$",),
    "AUD": ("a$",),
}


def _ocr_fold(word: str) -> str:
    # OCR confuses 0/o and 1/l/i; fold them so "N0RTHW1ND" supports "Northwind". A plural
    # "s" is dropped too, so "chair" is supported by "chairs".
    folded = word.translate(_OCR_TABLE)
    return folded[:-1] if len(folded) > 3 and folded.endswith("s") else folded


_OCR_TABLE = str.maketrans("01i", "oll")
