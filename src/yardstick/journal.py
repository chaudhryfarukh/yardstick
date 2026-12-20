"""A JSON Lines stream of samples, written as they finish, that a run can resume from.

The first line is a header saying what produced the samples: the suite's content hash,
the models and judge with their parameters, and the number of repeats. Every other line
is one sample. Each line is flushed when it is written, so a crash loses at most the
line in progress, and a long run can be watched or consumed while it is going. A torn
last line is dropped when the file is read back.

Resuming keeps every sample that finished without an error and runs the rest, without
calling a provider for the kept ones and without scoring them again. Errored samples
are retried, since the usual reason to resume is that a provider was down.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from types import TracebackType
from typing import IO, Literal

from pydantic import BaseModel, ValidationError

from yardstick.errors import RunFileError, SuiteError
from yardstick.results import SCHEMA_VERSION, ModelInfo, Sample

SampleKey = tuple[str, str, int]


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

    def differences(self, other: JournalHeader) -> list[str]:
        fields = ("schema_version", "suite_hash", "repeats", "models", "judge")
        return [f for f in fields if getattr(self, f) != getattr(other, f)]


def sample_key(sample: Sample) -> SampleKey:
    return sample.model, sample.case, sample.repeat


def read_journal(path: Path) -> tuple[JournalHeader, list[Sample], int]:
    """Header, samples in file order, and the byte length of the complete lines."""
    try:
        data = path.read_bytes()
    except FileNotFoundError as exc:
        raise RunFileError(f"sample stream not found: {path}") from exc
    complete = data.rfind(b"\n") + 1
    lines = data[:complete].decode("utf-8").splitlines()
    if not lines:
        raise RunFileError(f"{path} has no header line")
    try:
        header = JournalHeader.model_validate_json(lines[0])
    except ValidationError as exc:
        raise RunFileError(f"{path} is not a yardstick sample stream") from exc
    samples = []
    for number, line in enumerate(lines[1:], start=2):
        try:
            samples.append(Sample.model_validate_json(line))
        except ValidationError as exc:
            raise RunFileError(f"{path}, line {number}: not a sample") from exc
    return header, samples, complete


class SampleJournal:
    """Owns the stream file for one run. The runner calls `start`, then `write`."""

    def __init__(self, path: Path, *, resume: bool = False) -> None:
        self.path = path
        self.resume = resume
        self.restored = 0
        self.dropped_tail = False
        self._file: IO[str] | None = None

    def start(self, header: JournalHeader) -> tuple[dict[SampleKey, Sample], datetime]:
        """Open the file. Returns the samples to keep and when the run first started."""
        if not (self.resume and self.path.exists()):
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._file = self.path.open("w", encoding="utf-8")
            self._line(header.model_dump_json())
            return {}, header.started_at

        previous, samples, complete = read_journal(self.path)
        changed = previous.differences(header)
        if changed:
            raise SuiteError(
                f"{self.path} was written by a different run ({', '.join(changed)} changed); "
                "remove it or stream to another file"
            )
        if complete < self.path.stat().st_size:
            # A torn line from a crash mid-write: cut it off so the next line starts clean.
            with self.path.open("r+b") as f:
                f.truncate(complete)
            self.dropped_tail = True
        latest = {sample_key(s): s for s in samples}  # a retried sample's last line wins
        kept = {k: s for k, s in latest.items() if s.error is None}
        self.restored = len(kept)
        self._file = self.path.open("a", encoding="utf-8")
        return kept, previous.started_at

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
