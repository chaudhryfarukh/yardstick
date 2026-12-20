"""The run file: every sample with its output and scores, plus what produced it.

Summaries are derived from the samples whenever they're needed (`report`, `compare`).
The copy of the summary written next to the samples is for other tools to read; yardstick
itself never trusts it.
"""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from yardstick.errors import RunFileError
from yardstick.pricing import Price
from yardstick.scorers import ScoreResult
from yardstick.stats import IntervalMethod

SCHEMA_VERSION = 1


class Sample(BaseModel):
    model: str
    case: str
    repeat: int
    output: str = ""
    error: str | None = None
    latency_s: float | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cached: bool = False
    stop_reason: str | None = None
    served_model: str | None = None
    scores: list[ScoreResult] = Field(default_factory=list)
    score: float | None = None
    passed: bool | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and self.score is not None


class ModelInfo(BaseModel):
    label: str
    provider: str
    model: str
    base_url: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)


class ScorerInfo(BaseModel):
    name: str
    type: str
    weight: float


class CaseInfo(BaseModel):
    id: str
    tags: list[str] = Field(default_factory=list)


class RunResult(BaseModel):
    model_config = ConfigDict(extra="ignore")

    schema_version: int = SCHEMA_VERSION
    yardstick_version: str
    suite: str
    suite_path: str
    suite_hash: str
    started_at: datetime
    finished_at: datetime
    repeats: int
    seed: int
    # Run files from 0.1 have no such field; they get the current default.
    interval: IntervalMethod = "auto"
    models: list[ModelInfo]
    judge: ModelInfo | None = None
    scorers: list[ScorerInfo]
    cases: list[CaseInfo]
    samples: list[Sample]
    pricing: dict[str, Price] = Field(default_factory=dict)

    @property
    def simulated(self) -> bool:
        """True when any answer or verdict came from the fake provider."""
        infos = [*self.models, *([self.judge] if self.judge else [])]
        return any(info.provider == "fake" for info in infos)


def combine(
    results: list[ScoreResult], weights: dict[str, float]
) -> tuple[float | None, bool | None, str | None]:
    """Weighted mean score, conjunctive pass, or the first scorer error."""
    for result in results:
        if result.error is not None:
            return None, None, f"{result.scorer}: {result.error}"
    if not results:
        return None, None, "no scorer applies to this case"
    total = sum(weights[r.scorer] for r in results)
    score = sum(weights[r.scorer] * (r.value or 0.0) for r in results) / total
    return score, all(bool(r.passed) for r in results), None


def _clean(value: Any) -> Any:
    # JSON has no NaN; a NaN that reached a file would make it unreadable elsewhere.
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clean(v) for v in value]
    return value


def save_run(run: RunResult, path: Path, *, summary: Any = None) -> None:
    data = run.model_dump(mode="json")
    if summary is not None:
        data["summary"] = summary
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(_clean(data), ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def load_run(path: Path) -> RunResult:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise RunFileError(f"run file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise RunFileError(f"{path} is not JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise RunFileError(f"{path} is not a yardstick run file")
    version = data.get("schema_version")
    if version != SCHEMA_VERSION:
        raise RunFileError(
            f"{path} has schema version {version}; this yardstick reads version {SCHEMA_VERSION}"
        )
    try:
        return RunResult.model_validate(data)
    except ValidationError as exc:
        raise RunFileError(f"{path} is not a valid run file: {exc.error_count()} errors") from exc
