"""Checks for structured output: JSON validity, field-level match, numeric tolerance."""

from __future__ import annotations

import json
import math
import re
from typing import Any, Literal

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from pydantic import Field, field_validator

from yardstick.scorers.base import BaseScorer, ScoreResult, ScoringContext
from yardstick.scorers.text import NormalizeStep, normalize

_FENCE = re.compile(r"```(?:json|JSON)?\s*\n(.*?)```", re.DOTALL)
_NUMBER = re.compile(r"[-+]?(?:\d[\d,.]*\d|\d|\.\d+)")
_MISSING = object()


def extract_json(text: str) -> Any:
    """Parse the JSON value a model meant to return.

    Models wrap JSON in code fences or add a sentence before it. We accept, in order: the
    whole text, the first fenced block, then the first decodable object or array. Being
    lenient here keeps "format compliance" and "content correctness" separate; suites that
    care about strict formatting can add a regex or exact scorer for that.
    """
    stripped = text.strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass
    for block in _FENCE.findall(text):
        try:
            return json.loads(block)
        except json.JSONDecodeError:
            continue
    decoder = json.JSONDecoder()
    for i, ch in enumerate(stripped):
        if ch in "{[":
            try:
                value, _ = decoder.raw_decode(stripped, i)
            except json.JSONDecodeError:
                continue
            return value
    raise ValueError("no JSON value found in output")


def _lookup(data: Any, path: str) -> Any:
    current = data
    for part in path.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        elif isinstance(current, list) and part.isdigit() and int(part) < len(current):
            current = current[int(part)]
        else:
            return _MISSING
    return current


def _decimal_mark(token: str) -> str | None:
    if "," in token and "." in token:
        return "," if token.rfind(",") > token.rfind(".") else "."
    if token.count(",") == 1:
        # "12,5" is a decimal comma; "1,250" is read as a thousands separator.
        return "," if len(token) - token.index(",") - 1 != 3 else None
    if token.count(".") == 1:
        return "."
    return None  # "1.234.567" or "1,234,567": separators only


def parse_number(text: str) -> float | None:
    """Last number in `text`, read with either decimal mark and Arabic-Indic digits.

    When both marks appear the later one is the decimal ("1.234,50" and "1,234.50" are
    both 1234.5). A lone comma followed by exactly three digits is a thousands separator,
    so "1,250" is 1250; a lone dot is always a decimal point, so "1.250" is 1.25.
    """
    matches = _NUMBER.findall(normalize(text, ["nfkc", "digits"]))
    if not matches:
        return None
    token = matches[-1]
    mark = _decimal_mark(token)
    if mark is None:
        digits = re.sub(r"[,.]", "", token)
    else:
        whole, _, fraction = token.rpartition(mark)
        digits = re.sub(r"[,.]", "", whole) + "." + fraction
    try:
        return float(digits)
    except ValueError:
        return None


def _show(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def _close(expected: float, actual: float, abs_tol: float, rel_tol: float) -> bool:
    return math.isclose(actual, expected, rel_tol=rel_tol, abs_tol=abs_tol)


class JsonSchema(BaseScorer):
    """Output parses as JSON and validates against a JSON Schema (draft 2020-12)."""

    type: Literal["json_schema"] = "json_schema"
    json_schema: dict[str, Any]

    @field_validator("json_schema")
    @classmethod
    def _valid_schema(cls, value: dict[str, Any]) -> dict[str, Any]:
        try:
            Draft202012Validator.check_schema(value)
        except SchemaError as exc:
            raise ValueError(f"invalid JSON Schema: {exc.message}") from exc
        return value

    async def score(self, output: str, ctx: ScoringContext) -> ScoreResult | None:
        try:
            data = extract_json(output)
        except ValueError as exc:
            return self.result(0.0, False, str(exc))
        errors = sorted(
            Draft202012Validator(self.json_schema).iter_errors(data), key=lambda e: e.json_path
        )
        if not errors:
            return self.result(1.0, True)
        shown = "; ".join(f"{e.json_path}: {e.message}" for e in errors[:3])
        more = f" (+{len(errors) - 3} more)" if len(errors) > 3 else ""
        return self.result(0.0, False, shown + more)


class JsonFields(BaseScorer):
    """Field-by-field comparison against `expected.fields`, with partial credit.

    Nested objects are compared leaf by leaf using dotted paths. An expected `null`
    means the field must be null or absent, which is how a case says "this isn't in the
    source text, don't make it up".
    """

    type: Literal["json_fields"] = "json_fields"
    key: str = "fields"
    abs_tol: float = Field(0.0, ge=0)
    rel_tol: float = Field(0.0, ge=0)
    normalize: tuple[NormalizeStep, ...] = ("nfkc", "casefold", "whitespace")
    unordered_lists: bool = False

    async def score(self, output: str, ctx: ScoringContext) -> ScoreResult | None:
        expected = ctx.case.expected.get(self.key)
        if not isinstance(expected, dict) or not expected:
            return None
        try:
            data = extract_json(output)
        except ValueError as exc:
            return self.result(0.0, False, str(exc))

        leaves = dict(self._flatten(expected))
        mismatches: list[str] = []
        for path, want in leaves.items():
            got = _lookup(data, path)
            if not self._matches(want, got):
                shown = "missing" if got is _MISSING else json.dumps(got, ensure_ascii=False)
                mismatches.append(
                    f"{path}: want {json.dumps(want, ensure_ascii=False)}, got {shown}"
                )
        matched = len(leaves) - len(mismatches)
        return self.result(
            matched / len(leaves),
            not mismatches,
            "; ".join(mismatches[:4]),
            mismatched=len(mismatches),
        )

    def _flatten(self, value: dict[str, Any], prefix: str = "") -> list[tuple[str, Any]]:
        items: list[tuple[str, Any]] = []
        for k, v in value.items():
            path = f"{prefix}{k}"
            if isinstance(v, dict) and v:
                items.extend(self._flatten(v, f"{path}."))
            else:
                items.append((path, v))
        return items

    def _matches(self, want: Any, got: Any) -> bool:
        if want is None:
            return got is _MISSING or got is None
        if got is _MISSING:
            return False
        if isinstance(want, bool) or isinstance(got, bool):
            return want is got
        if isinstance(want, int | float):
            number = got if isinstance(got, int | float) else parse_number(str(got))
            return number is not None and _close(
                float(want), float(number), self.abs_tol, self.rel_tol
            )
        if isinstance(want, str):
            return isinstance(got, str | int | float) and normalize(
                str(got), self.normalize
            ) == normalize(want, self.normalize)
        if isinstance(want, list):
            if not isinstance(got, list) or len(got) != len(want):
                return False
            if self.unordered_lists:
                remaining = list(got)
                for w in want:
                    hit = next((g for g in remaining if self._matches(w, g)), _MISSING)
                    if hit is _MISSING:
                        return False
                    remaining.remove(hit)
                return True
            return all(self._matches(w, g) for w, g in zip(want, got, strict=True))
        if isinstance(want, dict):
            # Reached for objects inside lists (top-level objects are flattened to paths).
            if not isinstance(got, dict):
                return False
            if not want:
                return not got
            return all(self._matches(v, got.get(k, _MISSING)) for k, v in want.items())
        return bool(want == got)


class Numeric(BaseScorer):
    """A number in the output is within tolerance of `expected.value`.

    The number comes from a JSON path when `json_path` is set, from the first capture
    group of `pattern` when that is set, and otherwise from the last number in the text.
    """

    type: Literal["numeric"] = "numeric"
    key: str = "value"
    abs_tol: float = Field(0.0, ge=0)
    rel_tol: float = Field(1e-9, ge=0)
    json_path: str | None = None
    pattern: str | None = None

    @field_validator("pattern")
    @classmethod
    def _one_group(cls, value: str | None) -> str | None:
        if value is None:
            return None
        try:
            groups = re.compile(value).groups
        except re.error as exc:
            raise ValueError(f"pattern does not compile: {exc}") from exc
        if groups < 1:
            raise ValueError("pattern needs a capture group around the number")
        return value

    async def score(self, output: str, ctx: ScoringContext) -> ScoreResult | None:
        want = ctx.case.expected.get(self.key)
        if want is None:
            return None
        got = self._extract(output)
        if got is None:
            return self.result(0.0, False, "no number found")
        ok = _close(float(want), got, self.abs_tol, self.rel_tol)
        return self.result(float(ok), ok, "" if ok else f"want {want}, got {got:g}", actual=got)

    def _extract(self, output: str) -> float | None:
        if self.json_path:
            try:
                value = _lookup(extract_json(output), self.json_path)
            except ValueError:
                return None
            if value is _MISSING or value is None or isinstance(value, bool):
                return None
            return float(value) if isinstance(value, int | float) else parse_number(str(value))
        if self.pattern:
            match = re.search(self.pattern, output)
            return parse_number(match.group(1)) if match else None
        return parse_number(output)
