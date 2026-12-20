import json

from typer.testing import CliRunner

from yardstick.cli import app
from yardstick.journal import JournalHeader, SampleJournal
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
