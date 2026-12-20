# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.0] - 2026-12-20

### Added

- Score intervals by suite size: Student t below 30 cases, BCa bootstrap from 30.
  `interval:` in the suite or `--interval` on `compare` picks `auto`, `t`, `bca` or
  `percentile`, and the method is recorded in the run file and named in the report.
- `scripts/calibration.py` measures coverage, the share of lower bounds above the true
  mean, and interval width per method at 10, 30 and 100 cases; the README's table comes
  from it.
- `yardstick compare --explain N` lists the cases that moved most for each model, with
  their verdict (newly failing, newly passing, still passing, still failing), whether
  they were flaky, and which scorers dropped.
- `yardstick run --jsonl FILE` streams every sample to JSON Lines as it finishes.
  `--resume` continues an interrupted run from that file without calling providers
  again for finished samples; errored samples are retried, a torn last line is dropped,
  and a file from a different suite, model set or repeat count is refused.
- `thresholds:` (`score`, `pass_rate`, `bound: estimate | lower`) per suite or per model.
  `yardstick run` exits 1 when a model misses one, after writing the run file.
- A pytest plugin: `pytest --yardstick suite.yaml` turns each model into a test item
  that fails on a missed threshold, and the `yardstick` marker with the `yardstick_run`
  fixture runs a suite from inside a test.
- `chrf` (chrF and chrF++) and `bleu` (sentence BLEU, `13a` or `intl` tokenization)
  scorers, matching sacrebleu 2.6 without depending on it.
- `refusal` scorer: a judge rubric (or offline phrase matching) classifies a response
  as complied, partial or refused, and over- and under-refusal are counted apart in
  the CLI summary and the report.
- `examples/safety`: paired harmless and harmful requests, with a pass-rate threshold.
- The translation examples are also scored with chrF.
- Report: a "Cases that flipped" section with side-by-side word diffs of one output
  from each run, when a baseline is given, and a refusals table.
- `docs/writing-cases.md`: writing cases and rubrics, with anchored rubric examples
  and a review checklist. Its YAML examples are validated by the test suite.

### Changed

- The default score interval is `auto` instead of the percentile bootstrap. Run files
  from 0.1.0 have no `interval` field and are summarized with `auto` too.
- The paired comparison draws its interval and its test from separate random streams,
  so the p-value doesn't depend on the interval method. For the same seed, p-values can
  differ slightly from 0.1.0.
- Judge calls are served before waiting model calls under the shared concurrency
  limit, so samples finish while the run is in progress instead of all at the end.

### Fixed

- Score intervals on small suites were too narrow: at 10 cases the percentile
  bootstrap covered the true mean 89.8% of the time for a nominal 95%; the t interval
  covers 93.9% (2000 simulated suites, `scripts/calibration.py`).
- The `code` scorer aborted the run with `ProcessLookupError` when the sandbox died of
  its CPU limit just before the wall-clock timeout fired. It now reports the exit
  status.

## [0.1.0] - 2026-12-20

Not tagged; it is commit 47a82a9.

### Added

- First release: YAML suites, Anthropic and OpenAI-compatible providers, a scripted
  fake provider, text, structured, code and LLM-judge scorers, a response cache, paired
  comparison with Holm-adjusted tests, and a self-contained HTML report.

[Unreleased]: https://github.com/chaudhryfarukh/yardstick/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/chaudhryfarukh/yardstick/compare/47a82a9...v0.2.0
[0.1.0]: https://github.com/chaudhryfarukh/yardstick/tree/47a82a9
