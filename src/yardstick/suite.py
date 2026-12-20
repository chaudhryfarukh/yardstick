"""Suite files: what to ask, which models to ask, and how to score the answers."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import jinja2
import yaml
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationError, model_validator

from yardstick.errors import SuiteError, describe
from yardstick.scorers import Scorer
from yardstick.spec import Case, ModelSpec, Thresholds
from yardstick.stats import IntervalMethod

# StrictUndefined: a typo in a variable name should stop the run, not send the model a
# prompt with a blank where the input should be.
_JINJA = jinja2.Environment(undefined=jinja2.StrictUndefined, autoescape=False)


class PromptSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    system: str | None = None
    template: str = Field(min_length=1)


class FakeSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    responses: str


class Suite(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    description: str = ""
    prompt: PromptSpec
    models: list[ModelSpec] = Field(min_length=1)
    judge: ModelSpec | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    repeats: int = Field(1, ge=1, le=100)
    concurrency: int = Field(4, ge=1, le=256)
    seed: int = 0
    # How score intervals are computed; `auto` is t below 30 cases, BCa from there on.
    interval: IntervalMethod = "auto"
    thresholds: Thresholds | None = None
    scorers: list[Scorer] = Field(min_length=1)
    cases: list[Case] = Field(min_length=1)
    fake: FakeSpec | None = None
    pricing: str | None = None

    _base_dir: Path = PrivateAttr(default_factory=Path.cwd)
    _path: Path | None = PrivateAttr(default=None)
    _source_hash: str = PrivateAttr(default="")
    _system: jinja2.Template | None = PrivateAttr(default=None)
    _template: jinja2.Template | None = PrivateAttr(default=None)

    @model_validator(mode="after")
    def _check(self) -> Suite:
        _unique("model id", [m.label for m in self.models])
        _unique("case id", [c.id for c in self.cases])
        _unique("scorer name", [s.name for s in self.scorers])
        if self.judge is None and any(s.needs_judge for s in self.scorers):
            judged = [s.name for s in self.scorers if s.needs_judge]
            raise ValueError(f"scorers {judged} need a judge: add a top-level 'judge:' model")
        try:
            self._template = _JINJA.from_string(self.prompt.template)
            if self.prompt.system:
                self._system = _JINJA.from_string(self.prompt.system)
        except jinja2.TemplateSyntaxError as exc:
            raise ValueError(f"prompt template, line {exc.lineno}: {exc.message}") from exc
        return self

    @property
    def base_dir(self) -> Path:
        return self._base_dir

    @property
    def path(self) -> Path | None:
        return self._path

    @property
    def source_hash(self) -> str:
        return self._source_hash

    def resolve(self, relative: str) -> Path:
        return (self._base_dir / relative).resolve()

    def params_for(self, model: ModelSpec) -> dict[str, Any]:
        return {**self.params, **model.params}

    def thresholds_for(self, label: str) -> Thresholds | None:
        model = next(m for m in self.models if m.label == label)
        return model.thresholds or self.thresholds

    def render(self, case: Case) -> tuple[str | None, str]:
        """(system, user) prompts for one case."""
        assert self._template is not None
        try:
            prompt = self._template.render(**case.vars)
            system = self._system.render(**case.vars) if self._system else None
        except jinja2.UndefinedError as exc:
            raise SuiteError(f"case {case.id!r}: {exc.message}") from exc
        return system, prompt


def _unique(what: str, values: list[str]) -> None:
    dupes = sorted(v for v, n in Counter(values).items() if n > 1)
    if dupes:
        raise ValueError(f"duplicate {what}: {', '.join(dupes)}")


def _load_cases(path: Path) -> tuple[list[Any], str]:
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise SuiteError(f"cases file not found: {path}") from exc
    try:
        if path.suffix == ".jsonl":
            cases = [json.loads(line) for line in text.splitlines() if line.strip()]
        else:
            cases = yaml.safe_load(text)
    except (json.JSONDecodeError, yaml.YAMLError) as exc:
        raise SuiteError(f"{path}: cannot parse cases: {exc}") from exc
    if not isinstance(cases, list):
        raise SuiteError(f"{path}: expected a list of cases")
    return cases, text


def load_suite(path: Path) -> Suite:
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise SuiteError(f"suite file not found: {path}") from exc
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise SuiteError(f"{path}: invalid YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise SuiteError(f"{path}: expected a mapping at the top level")

    digest = hashlib.sha256(text.encode("utf-8"))
    if isinstance(raw.get("cases"), str):
        raw["cases"], cases_text = _load_cases(path.parent / raw["cases"])
        digest.update(cases_text.encode("utf-8"))

    try:
        suite = Suite.model_validate(raw)
    except ValidationError as exc:
        raise SuiteError(f"{path} is not a valid suite:\n{describe(exc)}") from exc
    suite._base_dir = path.parent.resolve()
    suite._path = path
    suite._source_hash = digest.hexdigest()[:16]
    return suite
