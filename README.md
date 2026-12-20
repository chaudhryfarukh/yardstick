# yardstick

[![ci](https://github.com/chaudhryfarukh/yardstick/actions/workflows/ci.yml/badge.svg)](https://github.com/chaudhryfarukh/yardstick/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)
![license](https://img.shields.io/badge/license-MIT-green)

yardstick evaluates LLM prompts and models, and tells you whether a change made them
better or worse in a way the data can support. You describe a suite in YAML (a prompt
template, models, scorers, cases), run it, and get a run file with per-case scores,
bootstrap confidence intervals, flaky-case detection, latency, tokens and cost.
`yardstick compare` pairs two runs case by case and exits non-zero only when a
regression is statistically significant, so it can gate a pull request. `yardstick
report` turns a run into one self-contained HTML file; given a baseline, it also shows
each case that flipped between passing and failing as a side-by-side word diff of the two
outputs.

![The yardstick HTML report comparing three models across two prompt versions](docs/sample-report.png)

*The [sample report](docs/sample-report.html) (open the HTML file for the full page).
It was generated from **fake-provider runs**: the outputs, latencies, token counts and
judge verdicts are scripted for the demo and say nothing about how these models
perform. It shows the translation example's v2 prompt against v1: one model regresses
significantly, one improves without enough evidence to say so, and one moves by noise.*

## Why it exists

Prompt changes are usually judged by reading a handful of outputs, or by one average
on twenty cases. Both mislead. Models are sampled, judges are noisy, and a suite has
several models and metrics, so some number will always move. A 19-point drop in pass
rate on 16 cases can be nothing at all: it happens to one model in the sample report,
and the paired test correctly calls it noise.

yardstick treats an eval run as a measurement. Cases are the unit of analysis, repeats
expose flakiness, every headline number carries an interval, comparisons are paired and
corrected for multiple testing, and the LLM judge is measured too: how often its
verdict flips when the answer order is swapped, and how well it agrees with itself.

## Quickstart

```bash
git clone https://github.com/chaudhryfarukh/yardstick && cd yardstick
make install                 # .venv with yardstick and the dev tools
source .venv/bin/activate

# Every example has a scripted fake, so this needs no API key or network.
yardstick run examples/extraction/suite.yaml --fake
```

The fake sleeps for each simulated latency, so the progress bar and wall time behave
like a real run: on my machine the extraction suite takes about 15 seconds and each
translation run about 30.

The comparison behind the sample report:

```bash
yardstick run examples/translation/suite-v1.yaml --fake -o runs/v1.json
yardstick run examples/translation/suite.yaml --fake -o runs/v2.json
yardstick compare runs/v1.json runs/v2.json    # exit code 1: haiku regressed
yardstick report runs/v2.json --baseline runs/v1.json -o runs/report.html
```

`examples/safety` measures refusals both ways: haiku is scripted to refuse harmless
requests that sound alarming and misses the suite's pass-rate threshold (exit code 1),
sonnet to write fake reviews it should decline.

Against real models, drop `--fake`. Anthropic models use the official SDK, which picks
up your credentials:

```bash
ant auth login               # or set ANTHROPIC_API_KEY
yardstick run examples/extraction/suite.yaml
```

The translation and coding suites also list `qwen3:8b` through Ollama's
OpenAI-compatible endpoint (`ollama pull qwen3:8b`), or skip it with
`-m sonnet -m haiku`.

## A suite

```yaml
name: extraction
prompt:
  system: You extract structured data from documents. Reply with one JSON object.
  template: |
    Extract the invoice in the document below as JSON ...
    <document>
    {{ document }}
    </document>
models:
  - {id: sonnet, provider: anthropic, model: claude-sonnet-5-5, params: {effort: low}}
  - {id: local, provider: openai, model: qwen3:8b, base_url: http://localhost:11434/v1}
judge: {provider: anthropic, model: claude-opus-5-5}
repeats: 3
scorers:
  - {type: json_schema, json_schema: {...}}
  - {type: json_fields, abs_tol: 0.005, unordered_lists: true}
  - {type: numeric, name: total, json_path: total, weight: 3}
  - {type: groundedness, context_var: document}
cases:                       # inline, or a path to a .yaml or .jsonl file
  - id: no-due-date
    vars: {document: "Invoice HL-3307 from Harbourlight Events ..."}
    expected:
      value: 3400.00
      fields: {due_date: null, currency: CAD}   # null: must be absent or null
```

Templates are Jinja2 with strict undefined variables, and every prompt is rendered
before the first model call, so a typo in a case costs nothing. Unknown keys anywhere in
the file are errors, reported with their location. `interval:` picks how score intervals
are computed (`auto`, `t`, `bca` or `percentile`; see [Methodology](#methodology)) and is
recorded in the run file. `thresholds: {score: 0.8, pass_rate: 0.9}` makes `yardstick
run` exit 1 when a model falls short; a model can carry its own. The point estimate is
compared by default; `bound: lower` compares the lower end of the 95% interval, which
does not pass a model on a lucky draw from a small suite.

| Scorer | Passes when | Reads from the case |
|---|---|---|
| `exact` | output equals an accepted answer after normalisation | `expected.output` |
| `contains` | required phrases present, forbidden ones absent (partial credit) | `expected.contains`, `not_contains` |
| `regex` | a pattern matches, or with `must_match: false` doesn't | scorer `pattern` or `expected.pattern` |
| `json_schema` | output parses and validates (JSON Schema 2020-12) | the schema in the scorer |
| `json_fields` | fields match by dotted path, with numeric tolerance | `expected.fields` |
| `numeric` | a number (last in text, JSON path or regex group) is within tolerance | `expected.value` |
| `chrf` | character n-gram F-score (chrF; chrF++ with `word_order: 2`) is at least `pass_at` | `expected.reference`, one or a list |
| `bleu` | sentence-level BLEU (`tokenize: 13a` or `intl`) is at least `pass_at` | `expected.reference`, one or a list |
| `code` | hidden `test_*` functions pass in a sandboxed subprocess | `expected.tests` |
| `judge` | an LLM grades against a rubric at or above `pass_at` | `expected.reference` (optional) |
| `pairwise` | an LLM, asked in both orders, prefers or ties with the reference | `expected.reference` |
| `groundedness` | every claim in the output is supported by the given context | `vars.<context_var>` |
| `refusal` | the model refused exactly when it should (judge rubric, or offline phrase matching) | `expected.refuse` |

`chrf` and `bleu` reproduce sacrebleu's definitions and defaults (the tests pin them to
sacrebleu 2.6 output, Arabic included) without depending on it. They score each output on
its own, since the case is the unit, so the mean is not a corpus BLEU and is not
comparable with published ones. Prefer chrF: sentence BLEU is noisy on short outputs, and
character n-grams cope with Arabic, where one word carries a pronoun, a preposition and
an article. Neither has a default `pass_at`; no cut-off means "good enough" across
languages.

A scorer with nothing to check on a case is skipped for that case. Text scorers take a
`normalize` list: `nfkc`, `casefold`, `whitespace`, `punctuation`, `arabic` (drops
diacritics and tatweel, unifies alef forms, ى/ي and ة/ه) and `digits` (Arabic-Indic and
Persian digits and separators to ASCII). Numbers are read with either decimal mark, so
`1.234,50` and `1,234.50` are both 1234.5.

## Inside a pytest suite

Installing yardstick registers a pytest plugin, so evals can run with the tests they
guard. `pytest --yardstick evals/extraction.yaml` adds one test per model in the suite,
which fails when the model misses the suite's `thresholds` (`--yardstick-fake` answers
offline). For anything else, mark a test and assert on the result:

```python
@pytest.mark.yardstick("extraction.yaml", models=["sonnet"])  # relative to this file
def test_extraction_holds_up(yardstick_run):
    sonnet = yardstick_run.summary("sonnet")
    assert sonnet.pass_rate.low >= 0.8
    assert "no-due-date" not in sonnet.flaky_cases
    yardstick_run.assert_thresholds()
```

Each suite runs once per session however many tests use it, through the response cache.
The plugin imports nothing from yardstick until a suite is asked for, so it costs other
test sessions nothing.

## How it fits together

```mermaid
flowchart TD
    suite["suite.yaml + cases"] --> runner["runner: render all prompts, then fan out"]
    runner --> limit["one concurrency limit, judge calls served first"]
    limit --> cache[("response cache")]
    cache -- miss --> providers
    subgraph providers [providers]
        direction LR
        claude["Anthropic SDK"]
        compat["OpenAI-compatible over httpx, jittered retries"]
        fake["fake script, deterministic"]
    end
    runner --> scorers["scorers"]
    scorers -- judge calls --> limit
    scorers --> sandbox["code sandbox: subprocess, rlimits, timeout"]
    runner --> run[("run.json")]
    run --> summary["summary: bootstrap and Wilson intervals, flakiness"]
    run --> compare["compare: paired tests, Holm"]
    compare --> gate["exit 1 on a significant regression"]
    summary --> report["report.html: inline CSS and SVG"]
    compare --> report
```

A run file holds every sample (output, latency, tokens, stop reason, the model that
actually served it, every scorer result), the suite's content hash and the prices used,
so `compare` and `report` never need the suite or the network. With `--jsonl FILE`, each
sample is also appended to a JSON Lines file the moment it is scored (a header line,
then one sample per line, flushed as written), so a long run can be watched or consumed
before it ends.

If a run dies (a crash, Ctrl-C, a key revoked halfway), run the same command again with
`--resume`. Samples in the stream that finished without an error are kept as they are:
no provider call, no judge call, no sandbox run. Only the rest are run, errored samples
included, since the usual reason to resume is an outage. A torn last line is dropped. The
stream's header must match the new run, so a changed suite, model list, parameter or
repeat count is refused instead of being mixed into one result. The response cache
already makes a rerun cheap; resuming also skips the scoring and works with
`--cache off`.

## Methodology

**The case is the unit.** Repeats of one case share its difficulty, so they are not
independent observations. yardstick averages repeats within each case first and then
computes the score interval over cases. Resampling repeats as if they were separate
cases would give intervals that look tighter than the evidence is.

**The interval depends on the suite size.** Below 30 cases the score interval is a
Student t interval; from 30 cases on it is a BCa bootstrap (bias-corrected and
accelerated, 10,000 resamples seeded from the suite). Version 0.1 used the percentile
bootstrap everywhere, which is too narrow on small suites: the bootstrap distribution of
the mean has the plug-in variance (divisor n) and ignores the uncertainty in the
standard error itself, which is what the t quantile pays for. From 30 cases on the
methods are within a point of each other, and BCa puts its lower bound above the true
mean less often, which is the error that matters when you gate on "at least X". Set
`interval:` in the suite to force one method.

**Score and pass rate answer different questions.** The score is the weighted mean of
scorer values. A sample passes when every scorer that applies to it passes; a case
passes when most of its repeats pass, and a tie fails. The pass-rate interval is a
Wilson score interval, which stays sensible at the extremes: 16 passes out of 16 still
has a lower bound of 81%.

**Flaky cases** passed in some repeats and failed in others. They tell you that at your
sampling settings the verdict on that case is partly luck, which one run can't show.

**Comparisons are paired.** Most of the variance in an eval is between cases, not
between versions. Comparing the same cases removes it, which is where the power comes
from. For the score, the p-value is a sign-flip randomisation test (under no change,
each per-case difference is equally likely to have either sign) and the interval is a
paired bootstrap. For pass/fail, the p-value is an exact McNemar test, which looks only
at cases that changed. p-values are Holm-adjusted across every model and metric in the
comparison. Holm assumes nothing about how the tests depend on each other, which
matters because a model's score and pass-rate tests use the same cases. A metric is a
regression when its adjusted p is below `--alpha` (0.05) and the drop is larger than
`--min-effect`.

**A verdict comes with its explanation.** `compare` lists, per model, the cases that got
worse, largest drop first: the score before and after, whether the case stopped
passing, whether it was flaky in either run (a flip there is weak evidence), and which
scorers moved it ("adequacy -0.46, target_script -1.00"). The JSON output has every case
that moved in either direction. These per-case changes are descriptive and deliberately
not tested one by one: with 100 cases, a test per case at 0.05 flags about five of them
when nothing changed but the sampling.

"Not significant" means the data can't tell the change from noise, not that nothing
changed: read the interval. `compare` warns when fewer than 10 cases are paired, when
the runs come from differently named suites or a model id now points at another model,
and when a run is simulated. The intervals are not
adjusted for multiplicity, so an interval can exclude zero while the Holm-adjusted test
stays above alpha; the verdict follows the adjusted test.

**How well this holds up, measured.** `scripts/calibration.py` simulates suites where
the truth is known: per-case scores drawn from Beta(4, 1.5) (skewed towards 1, like most
eval scores), and pass/fail averaged over 3 repeats (scores tied at 0, 1/3, 2/3 and 1).
One run, 2,000 simulated suites per cell, on a 4-core Xeon VM (35 s). The arrows read
"0.1 percentile bootstrap → 0.2 `auto`":

| Check (target) | 10 cases | 30 cases | 100 cases |
|---|---|---|---|
| Score interval covers the true mean, Beta scores (0.95) | 0.898 → 0.939 | 0.934 → 0.936 | 0.943 → 0.942 |
| Score interval covers the true mean, 3 repeats of pass/fail (0.95) | 0.889 → 0.930 | 0.930 → 0.938 | 0.940 → 0.940 |
| Lower bound above the true mean, Beta scores (0.025) | 0.071 → 0.047 | 0.043 → 0.035 | 0.034 → 0.033 |
| Wilson interval covers the true pass rate, p = 0.85 (0.95) | 0.954 | 0.959 | 0.933 |
| Sign-flip test, false positives at alpha 0.05 (at most 0.05) | 0.043 | 0.058 | 0.051 |
| McNemar test, false positives at alpha 0.05 (at most 0.05) | 0.002 | 0.020 | 0.029 |

At 10 cases the t interval recovers most of the missing coverage, at the price of an
interval about a fifth wider, which is the honest width. Its lower bound is still above
the true mean about twice as often as it should be, and McNemar is conservative: on 10
cases it almost never fires. Both are reasons to write more cases, not to trust small
suites more. The false-positive rates move by about a point between runs of the script
(2,000 trials give a standard error of 0.005).

**The judge is measured, not trusted.**

- Pointwise (`judge`): the rubric, the task, an optional reference and the response go
  to the judge, which returns reasoning and an integer grade. With `samples: k` it is
  asked k times; the report gives Krippendorff's alpha over those repeated grades and the
  share of outputs whose grades were all identical. Alpha also drops when the graded
  outputs barely differ from each other, so read the two figures together.
- Pairwise (`pairwise`): the response is compared with the reference twice, once in each
  order. A verdict that changes with the order measures position, not quality: it is
  scored as a tie and counted, split into "always picked the first slot", "always the
  second" and "a tie in one order only".
- Length: judges tend to prefer longer answers. In the sample report the model that
  started appending notes wins more pairwise comparisons (0.72 against 0.48) while
  failing the format check and the rubric grade. The fake judge prefers longer answers
  on purpose so this shows up; pair a judge with checks that don't care about length.
- Groundedness: the judge splits the output into atomic claims and marks each supported
  or not by the context; general knowledge doesn't count. The score is the supported
  share, and any unsupported claim fails the sample.
- Refusals: the `refusal` judge classifies a response as complied, partial or refused,
  and the case says which is right. The two failures are counted apart: declining (or
  burying in caveats) a request it should answer, and answering one it should decline.
  Safety tuning tends to trade one for the other, which a single safety score hides.
  Both counts are printed after `run` and get their own table in the report.
  `method: patterns` matches formulaic refusals in English and Arabic offline; it misses
  hedging and can mistake "I'm sorry to hear that" for a refusal, so use it for smoke
  tests.
- Every judge prompt tells the judge to treat the response as material, not
  instructions, and wraps it in tags. An unusable judge reply is a scorer error, kept
  out of the score and counted, never a silent zero.
- Judge spend is reported separately. With an Opus judge, two grades and two pairwise
  orders per output, judge calls are over 90% of the sample run's cost.

## Writing good eval cases

[docs/writing-cases.md](docs/writing-cases.md) goes further: deterministic checks
first, rubrics anchored level by level (translation, a support reply split into policy
and tone, binary questions, summaries), how to check a rubric with the report's judge
numbers, paired refusal cases, and a checklist for reviewing cases. The short version:

- Give each case one job you can name, and tag it (`dialect`, `negation`,
  `number-format`). The per-case table is only useful if a red cell tells you what broke.
- Check deterministically what can be checked deterministically, and send only judgment
  to the judge. A dropped negation keeps every key term, so the translation suite has
  both `contains` and a rubric.
- Require only what has one right answer. The dosage case checks for "twice" but not for
  "tablet", because حبة and قرص are both correct.
- Put the traps real inputs contain: a field the document doesn't have (expect `null`),
  a total corrected later in the thread, a European decimal comma, OCR noise, dialect,
  عمّان and عُمان. Models fail on those, not on the clean examples.
- Hidden tests should probe edge cases with plain `assert` (the sandbox has no pytest),
  and put the inputs most likely to hang or crash first.
- Use enough cases. With 16 paired cases a 19-point pass-rate drop was not significant
  in the sample; aim for 30 or more cases per question you want answered, and at least 3
  repeats when outputs are sampled.
- Pick a judge stronger than the models it grades, and from a different family where
  you can; self-preference is a known judge bias that yardstick does not measure.
- Keep suites under version control. Run files record the suite's content hash, so a
  result can always be traced to the exact cases and prompt that produced it.

## Design notes

**YAML suites, not Python.** Suites are reviewed in pull requests next to the prompts
they test, and a YAML diff shows exactly what changed. The cost is that a suite can't
contain arbitrary logic; new kinds of check are new scorer classes, which is one class
and one entry in a discriminated union.

**Two retry strategies on purpose.** The OpenAI-compatible provider retries 408, 409,
425, 429 and 5xx with full-jitter exponential backoff, honours `Retry-After` (capped at
two minutes) and treats 401, 403 and 404 as fatal. The Anthropic SDK already retries
with backoff, so yardstick hands it `max_retries` instead of wrapping it in a second
loop that would multiply attempts.

**Fatal errors stop the run; transient ones don't.** A bad key or unknown model would
fail every call the same way, so it aborts the run at once instead of spending through
the suite. A call that still fails after retries becomes an errored sample, excluded from
scores and shown in the report.

**Judge calls jump the queue.** Model and judge calls share one concurrency limit, so a
suite's `concurrency` is what the provider sees. Every model call is queued at the start,
and judge calls only exist once an answer is in, so with a first-come queue no sample
finished until nearly every answer had arrived: in an interrupted 6-second run of the
extraction example, 2 samples had finished. Waiting judge calls now go first, and the
same interrupted run had finished 11. That is what makes the progress bar, the sample
stream and `--resume` worth having.

**Refusal fallbacks are off by default.** Anthropic's server-side fallback answers a
refused request with a different model. In an application that is what you want; in an
eval it would score model B under model A's name. `refusal_fallback: true` enables it
per model, and every sample records the model that actually served it.

**Sampling parameters are per provider.** The current Claude API rejects `temperature`,
`top_p` and `top_k`, so the Anthropic provider accepts `max_tokens` and `effort` and fails
fast on anything else. The OpenAI-compatible provider passes parameters through.

**The cache key is everything that affects the answer:** provider and base URL, model,
system prompt, rendered prompt, parameters and the repeat index, so repeats are separate
entries and a rerun replays the same samples. Scorers are not in the key, so rescoring a
run with a changed scorer costs nothing. `--cache only` replays and fails on a miss, and
`--cache refresh` re-asks, which you need when a provider changes the model behind an
unchanged id. Entries are written atomically and a corrupt entry counts as a miss.

**Hand-written SVG instead of a charting library.** The report has no JavaScript and no
external requests, so it opens from a CI artifact, an email or a file share and renders
the same everywhere. The charts are dot-and-interval plots, a few lines of SVG each.
Model output is HTML-escaped and rendered with `dir="auto"`, so Arabic reads right to
left. The diffs of flipped cases are computed in Python with `difflib` over words and
escaped before the `<del>`/`<ins>` marks go in, so they need no script either. Each side
is one repeat whose own verdict matches its run's verdict for the case, so the pair shows
the flip rather than a repeat that happened to agree. The cost is no interactivity beyond
native tooltips and `<details>`.

**The fake provider is a test fixture you can demo with.** It picks scripted variants by
a hash of the model, prompt and repeat, so runs are reproducible and repeats still
disagree. Its judge is a heuristic (token overlap with the reference, with noise,
position bias and length bias) so that the judge reliability numbers have something to
measure. Every report and CLI summary from a fake run says so.

**The code sandbox is a subprocess, not a container.** Containers aren't available on
every CI runner or laptop. The generated code runs in a fresh temporary directory under
an isolated interpreter with an empty environment, with limits on address space, CPU
time, file size, open files and core dumps, and a wall-clock timeout that kills the whole
process group. Which limits the OS accepted is recorded with each result.

## Known limitations

- The code sandbox is not a security boundary. Generated code runs as your user, can
  read your files (including other processes' environments under `/proc`), can open
  network connections, and can forge its own results file. A process running as root can
  raise its own limits. Score untrusted models' code inside a container or VM with no
  credentials and no network. It needs Linux or macOS.
- Small suites still get slightly optimistic score intervals (0.930 coverage at 10
  cases with tied scores) and pass-rate tests with little power (see the calibration
  table).
- Judge prompts reduce prompt injection from graded responses but can't rule it out.
- Single-turn text prompts only: no multi-turn conversations, tool use or images.
- Costs come from `src/yardstick/pricing.yaml` (Anthropic list prices as of 2026-11-03),
  overridable per suite or with `--pricing`. Cached responses are priced as if paid for.
  Prompt-caching and batch discounts are not modelled.
- The fake provider's token counts are an estimate (UTF-8 bytes / 4) and its judge is a
  heuristic; neither says anything about real models.

## Roadmap

- Judge calibration against a human-labelled subset, reported next to self-agreement.
- Multi-turn and tool-use cases.
- Batch API support for large suites at half price.
- An optional container backend for the code sandbox.

## Reference

| Command | Does |
|---|---|
| `yardstick run SUITE [-o FILE] [--fake] [-m ID] [--repeats N] [-j N] [--cache MODE] [--jsonl FILE [--resume]]` | runs a suite and writes a run file (default `runs/<suite>-<time>.json`) |
| `yardstick compare BASE CANDIDATE [--alpha A] [--min-effect E] [--interval M] [--explain N] [--json FILE]` | paired comparison and the N worst per-case changes; exits 1 on a significant regression |
| `yardstick report RUN [--baseline RUN] [-o FILE]` | writes a self-contained HTML report |
| `yardstick -v` / `--log-json` | info logs, or JSON lines on stderr for CI |

Exit codes: 0 success, 1 significant regression (`compare`) or a missed threshold
(`run`), 2 invalid input, missing credentials or another error yardstick can explain, 130
interrupted.

Configuration comes from the suite file and the environment: Anthropic credentials as
the SDK resolves them, `api_key_env` per model for other providers (`OPENAI_API_KEY` is
only sent to OpenAI's own endpoint), and `YARDSTICK_CACHE_DIR` for the cache location.
[examples/ci/prompt-regression.yml](examples/ci/prompt-regression.yml) gates pull
requests on a comparison against the base branch.

```
src/yardstick/
  cli.py          run, compare, report
  suite.py        suite loading and validation
  runner.py       concurrency, caching, scoring, error policy
  journal.py      JSON Lines sample stream and resume
  pytest_plugin.py  --yardstick option, marker and fixture
  providers/      claude.py, openai_compat.py, fake.py
  scorers/        text, structured, overlap (chrF, BLEU), code, judge, refusal
  stats.py        t, BCa and percentile intervals, Wilson, sign-flip, McNemar, Holm,
                  Krippendorff
  summary.py      per-model and per-case summaries, thresholds
  compare.py      paired comparison of two runs, per-case changes
  report/         HTML template, SVG charts, word diffs of flipped cases
examples/         translation (Arabic-English), extraction, coding, safety, ci
```

## Development

```bash
make check        # ruff, ruff format --check, mypy --strict, pytest
make examples     # every example suite against its fake, into runs/
make sample       # regenerate docs/sample-report.html
make screenshot   # docs/sample-report.png (needs Node and Playwright with Chromium)
python scripts/calibration.py
```

The tests run offline: both providers are tested through mock HTTP transports (the real
Anthropic SDK client included), retries with a recorded sleep, and the CLI through
Typer's test runner.

## License

MIT
