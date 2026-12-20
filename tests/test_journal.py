import json
from dataclasses import dataclass

import pytest
from typer.testing import CliRunner

from yardstick.cli import app
from yardstick.errors import ProviderError, RunFileError, SuiteError
from yardstick.journal import JournalHeader, SampleJournal, read_journal
from yardstick.providers import build_provider
from yardstick.results import Sample
from yardstick.runner import RunOptions, run_suite
from yardstick.suite import load_suite


def _lines(path):
    return path.read_text(encoding="utf-8").splitlines()


async def test_samples_are_streamed_as_they_finish(suite_path, tmp_path):
    path = tmp_path / "out" / "run.jsonl"
    seen = []

    def check(sample):
        # By the time the runner reports a sample, its line is already on disk.
        seen.append(sample)
        assert len(_lines(path)) == len(seen) + 1

    suite = load_suite(suite_path)
    with SampleJournal(path) as journal:
        run = await run_suite(suite, RunOptions(journal=journal), on_sample=check)

    header, *rows = _lines(path)
    meta = JournalHeader.model_validate_json(header)
    assert meta.suite_hash == suite.source_hash
    assert meta.repeats == 4
    assert [m.label for m in meta.models] == ["steady", "shaky"]
    assert meta.judge is not None
    streamed = [Sample.model_validate_json(row) for row in rows]
    assert sorted(streamed, key=lambda s: (s.model, s.case, s.repeat)) == sorted(
        run.samples, key=lambda s: (s.model, s.case, s.repeat)
    )


def test_run_command_streams_with_jsonl(suite_path, tmp_path):
    stream = tmp_path / "run.jsonl"
    result = CliRunner().invoke(
        app,
        ["run", str(suite_path), "-o", str(tmp_path / "run.json"), "--jsonl", str(stream),
         "--cache", "off"],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert f"samples streamed to {stream}" in result.stdout.replace("\n", "")
    header, *rows = _lines(stream)
    assert json.loads(header)["kind"] == "yardstick-samples"
    assert len(rows) == 24


SYSTEM = "Answer with a number only."


@dataclass
class Tally:
    calls: int = 0
    model_calls: int = 0


class Counting:
    """Wraps a provider, counts calls in a shared tally, and fails when `fail` says so."""

    def __init__(self, inner, tally, fail):
        self.inner = inner
        self.name = inner.name
        self.cache_identity = inner.cache_identity
        self.cacheable = False
        self.tally = tally
        self.fail = fail

    async def complete(self, request):
        self.tally.calls += 1
        if request.system == SYSTEM:
            self.tally.model_calls += 1
        error = self.fail(self.tally, request) if self.fail else None
        if error is not None:
            raise error
        return await self.inner.complete(request)

    async def aclose(self):
        await self.inner.aclose()


def factory(tally, fail=None):
    def build(spec, fake_script=None):
        return Counting(build_provider(spec, fake_script=fake_script), tally, fail)

    return build


async def test_a_crashed_run_resumes_without_calling_providers_again(suite_path, tmp_path):
    suite = load_suite(suite_path)
    path = tmp_path / "run.jsonl"
    fatal = ProviderError("HTTP 401: key revoked", status=401, fatal=True)
    # Model calls queue ahead of judge calls, so after 36 calls all 24 answers are in and
    # 12 samples have been judged: those are the ones that finished.
    with (
        pytest.raises(ProviderError, match="key revoked"),
        SampleJournal(path) as journal,
    ):
        await run_suite(
            suite,
            RunOptions(journal=journal),
            provider_factory=factory(Tally(), lambda t, _: fatal if t.calls > 36 else None),
        )
    _, finished, _ = read_journal(path)
    assert 0 < len(finished) < 24

    tally = Tally()
    seen: list[Sample] = []
    with SampleJournal(path, resume=True) as journal:
        run = await run_suite(
            suite, RunOptions(journal=journal), provider_factory=factory(tally),
            on_sample=seen.append,
        )  # fmt: skip
    assert journal.restored == len(finished)
    assert tally.model_calls == 24 - len(finished)
    assert len(seen) == len(run.samples) == 24
    by_key = {(s.model, s.case, s.repeat): s for s in run.samples}
    assert all(by_key[(s.model, s.case, s.repeat)] == s for s in finished)
    # The result keeps the run's order and its original start time.
    assert [(s.model, s.case, s.repeat) for s in run.samples[:2]] == [
        ("steady", "small", 0), ("steady", "small", 1),
    ]  # fmt: skip
    header, streamed, _ = read_journal(path)
    assert run.started_at == header.started_at
    assert len(streamed) == 24


async def test_errored_samples_are_retried_on_resume(suite_path, tmp_path):
    suite = load_suite(suite_path)
    path = tmp_path / "run.jsonl"
    outage = ProviderError("HTTP 503: unavailable", status=503)

    def down_after_8(tally, request):
        return outage if request.system == SYSTEM and tally.model_calls > 8 else None

    with SampleJournal(path) as journal:
        run = await run_suite(
            suite,
            RunOptions(journal=journal, models=["steady"]),
            provider_factory=factory(Tally(), down_after_8),
        )
    assert [s.case for s in run.samples if s.error] == ["neg"] * 4

    tally = Tally()
    with SampleJournal(path, resume=True) as journal:
        rerun = await run_suite(
            suite, RunOptions(journal=journal, models=["steady"]), provider_factory=factory(tally)
        )
    assert journal.restored == 8
    assert tally.model_calls == 4
    assert not any(s.error for s in rerun.samples)


async def test_a_torn_last_line_is_dropped(suite_path, tmp_path):
    suite = load_suite(suite_path)
    path = tmp_path / "run.jsonl"
    with SampleJournal(path) as journal:
        await run_suite(suite, RunOptions(journal=journal, models=["steady"], repeats=1))
    good = path.read_bytes()
    lines = good.splitlines(keepends=True)
    path.write_bytes(b"".join(lines[:-1]) + lines[-1][:40])  # the last write never finished

    tally = Tally()
    with SampleJournal(path, resume=True) as journal:
        run = await run_suite(
            suite,
            RunOptions(journal=journal, models=["steady"], repeats=1),
            provider_factory=factory(tally),
        )
    assert journal.dropped_tail
    assert journal.restored == 2
    assert tally.model_calls == 1
    assert len(run.samples) == 3
    assert len(read_journal(path)[1]) == 3


async def test_resuming_a_different_run_is_refused(suite_path, tmp_path):
    suite = load_suite(suite_path)
    path = tmp_path / "run.jsonl"
    with SampleJournal(path) as journal:
        await run_suite(suite, RunOptions(journal=journal, repeats=1))
    with (
        pytest.raises(SuiteError, match=r"different run \(repeats changed\)"),
        SampleJournal(path, resume=True) as journal,
    ):
        await run_suite(suite, RunOptions(journal=journal, repeats=2))


def test_a_corrupt_line_in_the_middle_is_an_error(tmp_path):
    path = tmp_path / "run.jsonl"
    header = JournalHeader(
        yardstick_version="test", suite="s", suite_hash="h", started_at="2026-12-01T00:00:00Z",
        repeats=1, models=[],
    )  # fmt: skip
    sample = Sample(model="m", case="c", repeat=0)
    path.write_text(
        "\n".join([header.model_dump_json(), "{not json", sample.model_dump_json()]) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(RunFileError, match="line 2"):
        read_journal(path)


def test_resume_needs_a_stream(suite_path):
    result = CliRunner().invoke(app, ["run", str(suite_path), "--resume"])
    assert result.exit_code == 2
    assert "--resume needs --jsonl" in result.stderr
