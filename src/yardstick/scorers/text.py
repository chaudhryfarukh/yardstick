"""Exact, substring and regex checks, with normalisation that copes with Arabic."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import field_validator

from yardstick.scorers.base import BaseScorer, ScoreResult, ScoringContext

NormalizeStep = Literal["nfkc", "casefold", "whitespace", "punctuation", "arabic", "digits"]

_TASHKEEL = re.compile("[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed]")
_TATWEEL = "\u0640"
_ALEF_FORMS = re.compile("[\u0622\u0623\u0625\u0671]")  # آ أ إ ٱ -> ا
# NFKC leaves Arabic-Indic digits alone (they are not compatibility characters), so a
# model that writes ٢٠٢٤ would otherwise never match an expected 2024.
# The Arabic decimal and thousands separators (U+066B, U+066C) are mapped too.
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹٫٬", "01234567890123456789.,")
_SPACE = re.compile(r"\s+")


def normalize(text: str, steps: Sequence[NormalizeStep]) -> str:
    for step in steps:
        match step:
            case "nfkc":
                text = unicodedata.normalize("NFKC", text)
            case "casefold":
                text = text.casefold()
            case "whitespace":
                text = _SPACE.sub(" ", text).strip()
            case "punctuation":
                text = "".join(ch for ch in text if not unicodedata.category(ch).startswith("P"))
            case "arabic":
                text = _TASHKEEL.sub("", text).replace(_TATWEEL, "")
                text = _ALEF_FORMS.sub("\u0627", text)
                text = text.replace("\u0649", "\u064a").replace("\u0629", "\u0647")  # ى->ي ة->ه
            case "digits":
                text = text.translate(_DIGITS)
    return text


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v) for v in value]
    return [str(value)]


class ExactMatch(BaseScorer):
    """Output equals the expected string (or any of a list of accepted strings)."""

    type: Literal["exact"] = "exact"
    key: str = "output"
    normalize: tuple[NormalizeStep, ...] = ("nfkc", "whitespace")

    async def score(self, output: str, ctx: ScoringContext) -> ScoreResult | None:
        accepted = _as_list(ctx.case.expected.get(self.key))
        if not accepted:
            return None
        got = normalize(output, self.normalize)
        hit = any(got == normalize(a, self.normalize) for a in accepted)
        return self.result(float(hit), hit, "" if hit else f"expected {accepted[0]!r}")


class Contains(BaseScorer):
    """Required phrases appear and forbidden ones don't. Partial credit per phrase."""

    type: Literal["contains"] = "contains"
    key: str = "contains"
    forbidden_key: str = "not_contains"
    normalize: tuple[NormalizeStep, ...] = ("nfkc", "casefold", "whitespace")

    async def score(self, output: str, ctx: ScoringContext) -> ScoreResult | None:
        required = _as_list(ctx.case.expected.get(self.key))
        forbidden = _as_list(ctx.case.expected.get(self.forbidden_key))
        if not required and not forbidden:
            return None
        haystack = normalize(output, self.normalize)
        missing = [p for p in required if normalize(p, self.normalize) not in haystack]
        present = [p for p in forbidden if normalize(p, self.normalize) in haystack]
        total = len(required) + len(forbidden)
        ok = total - len(missing) - len(present)
        problems = [f"missing {p!r}" for p in missing] + [f"contains {p!r}" for p in present]
        return self.result(ok / total, not problems, "; ".join(problems))


class RegexMatch(BaseScorer):
    """A pattern from the scorer config (same for every case) or from the case."""

    type: Literal["regex"] = "regex"
    pattern: str | None = None
    key: str = "pattern"
    must_match: bool = True
    fullmatch: bool = False
    ignore_case: bool = False

    @field_validator("pattern")
    @classmethod
    def _compiles(cls, value: str | None) -> str | None:
        if value is not None:
            try:
                re.compile(value)
            except re.error as exc:
                raise ValueError(f"pattern does not compile: {exc}") from exc
        return value

    async def score(self, output: str, ctx: ScoringContext) -> ScoreResult | None:
        pattern = self.pattern or ctx.case.expected.get(self.key)
        if pattern is None:
            return None
        flags = re.IGNORECASE if self.ignore_case else 0
        try:
            regex = re.compile(str(pattern), flags)
        except re.error as exc:
            return self.failure(f"case pattern does not compile: {exc}")
        text = output.strip()
        found = bool(regex.fullmatch(text) if self.fullmatch else regex.search(text))
        ok = found == self.must_match
        if ok:
            detail = ""
        elif self.must_match:
            detail = f"no match for /{pattern}/"
        else:
            detail = f"unexpected match for /{pattern}/"
        return self.result(float(ok), ok, detail)
