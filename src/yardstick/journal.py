"""A JSON Lines stream of samples, written as they finish.

The first line is a header saying what produced the samples: the suite's content hash,
the models and judge with their parameters, and the number of repeats. Every other line
is one sample. Each line is flushed when it is written, so a crash loses at most the
line in progress, and a long run can be watched or consumed while it is going.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from types import TracebackType
from typing import IO, Literal

from pydantic import BaseModel

from yardstick.results import SCHEMA_VERSION, ModelInfo, Sample


class JournalHeader(BaseModel):
    kind: Literal["yardstick-samples"] = "yardstick-samples"
    schema_version: int = SCHEMA_VERSION
    yardstick_version: str
    suite: str
    suite_hash: str
    started_at: datetime
    repeats: int
    models: list[ModelInfo]
    judge: ModelInfo | None = None


class SampleJournal:
    """Owns the stream file for one run. The runner calls `start`, then `write`."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._file: IO[str] | None = None

    def start(self, header: JournalHeader) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("w", encoding="utf-8")
        self._line(header.model_dump_json())

    def write(self, sample: Sample) -> None:
        self._line(sample.model_dump_json())

    def _line(self, text: str) -> None:
        if self._file is None:
            raise RuntimeError("journal not started")
        self._file.write(text + "\n")
        self._file.flush()

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None

    def __enter__(self) -> SampleJournal:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
