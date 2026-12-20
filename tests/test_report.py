import re

import pytest
from typer.testing import CliRunner

from tests.factories import make_run
from yardstick.cli import app
from yardstick.compare import compare_runs
from yardstick.report import render_report
from yardstick.report.charts import IntervalRow, heat_level, interval_chart, nice_ticks
from yardstick.report.diff import flipped_cases, word_diff
from yardstick.results import save_run
from yardstick.scorers import ScoreResult
from yardstick.summary import summarize

runner = CliRunner()


def _render(run, baseline=None):
    comparison = compare_runs(baseline, run, resamples=500) if baseline else None
    return render_report(
        run,
        summarize(run, resamples=500),
        comparison,
        baseline=baseline,
        baseline_label="base.json",
    )


@pytest.fixture
def run():
    return make_run(
        {
            "alpha": {"c1": [1.0, 1.0], "c2": [0.0, 1.0], "c3": [0.0, 0.0]},
            "beta": {"c1": [1.0, 1.0], "c2": [1.0, 1.0], "c3": [1.0, 0.0]},
        }
    )


def test_report_is_self_contained(run):
    html = _render(run)
    assert html.startswith("<!DOCTYPE html>")
    assert "<script" not in html
    assert "<link" not in html
    assert not re.search(r"""(src|href)\s*=\s*["']?(https?:)?//""", html)
    assert "@import" not in html
    assert html.count("<svg") >= 3


def test_model_output_is_escaped(run):
    sample = run.samples[0]
    sample.output = '<img src=x onerror="alert(1)"> </pre><script>alert(2)</script>'
    sample.passed = False
    html = _render(run)
    assert "<img src=x" not in html
    assert "<script>alert(2)" not in html
    assert "&lt;script&gt;alert(2)&lt;/script&gt;" in html


def test_arabic_output_keeps_its_direction(run):
    sample = run.samples[0]
    sample.output = "القطة نائمة على الأريكة"
    sample.passed = False
    html = _render(run)
    assert '<pre dir="auto">القطة نائمة على الأريكة</pre>' in html


def test_errors_are_listed_before_plain_failures(run):
    run.samples[1].passed = False
    run.samples[4].error = "provider error: HTTP 503"
    run.samples[4].score = None
    run.samples[4].passed = None
    html = _render(run)
    failures = html[html.index("Failures and errors") :]
    assert failures.index("HTTP 503") < failures.index("repeat 1")


def test_report_names_the_score_interval_method(run):
    assert "its interval (Student t)" in _render(run)


def test_simulated_runs_are_labelled(run):
    assert "Simulated data." not in _render(run)
    for model in run.models:
        model.provider = "fake"
    assert "Simulated data." in _render(run)


def test_comparison_section_appears_with_a_baseline(run):
    html = _render(run, baseline=make_run({"alpha": {"c1": [1.0], "c2": [1.0], "c3": [1.0]}}))
    assert "Change from baseline" in html
    assert "vs base.json" in html


def _flip_runs():
    base = make_run({"alpha": {"c1": [1.0, 1.0], "c2": [0.0, 0.0], "c3": [1.0, 1.0]}})
    new = make_run({"alpha": {"c1": [0.0, 0.0], "c2": [1.0, 1.0], "c3": [0.8, 0.8]}})
    for sample in base.samples:
        sample.output = f"The answer for {sample.case} is 42."
    for sample in new.samples:
        sample.output = f"The answer for {sample.case} is <b>41</b>."
    return base, new


def test_word_diff_marks_only_the_changed_words():
    before, after = word_diff("the cat sat down", "the cat stood down")
    assert before == "the cat <del>sat</del> down"
    assert after == "the cat <ins>stood</ins> down"


def test_word_diff_escapes_both_sides():
    before, after = word_diff("<i>x</i>", "<script>alert(1)</script>")
    # Once the diff's own tags are gone, no markup from the outputs is left.
    for side in (before, after):
        assert "<" not in re.sub(r"</?(ins|del)>", "", side)
    assert "&lt;<ins>script</ins>&gt;" in after


def test_word_diff_keeps_arabic_words_whole():
    before, after = word_diff("تم تسليم الطرد", "لم يتم تسليم الطرد")
    assert before == "<del>تم</del> تسليم الطرد"
    assert after == "<ins>لم يتم</ins> تسليم الطرد"


def test_flipped_cases_put_newly_failing_first():
    base, new = _flip_runs()
    comparison = compare_runs(base, new, resamples=200)
    flipped = flipped_cases(base, new, comparison.changes, limit=10, max_chars=100)
    assert [(f.change.case, f.change.flip) for f in flipped["alpha"]] == [
        ("c1", "newly failing"),
        ("c2", "newly passing"),
    ]
    first = flipped["alpha"][0]
    assert first.before.passed
    assert not first.after.passed
    assert first.moved() == [("check", -1.0)]


def test_flipped_cases_respect_the_limit():
    base, new = _flip_runs()
    comparison = compare_runs(base, new, resamples=200)
    flipped = flipped_cases(base, new, comparison.changes, limit=1, max_chars=100)
    assert [f.change.case for f in flipped["alpha"]] == ["c1"]


def test_report_shows_flipped_cases_side_by_side():
    base, new = _flip_runs()
    html = _render(new, baseline=base)
    start = html.index("Cases that flipped")
    section = html[start : html.index("</section>", start)]
    assert section.index("newly failing") < section.index("newly passing")
    assert "<del>42</del>" in section
    assert "<ins>&lt;b&gt;41&lt;/b&gt;</ins>" in section
    # c3 dropped but still passes, so it has no diff.
    assert "<code>c3</code>" not in section


def test_flipped_cases_need_the_baseline_outputs(run):
    assert "Cases that flipped" not in _render(run)
    base, new = _flip_runs()
    comparison = compare_runs(base, new, resamples=200)
    html = render_report(new, summarize(new, resamples=200), comparison, baseline_label="b")
    assert "Change from baseline" in html
    assert "Cases that flipped" not in html


def test_flaky_and_failing_cases_are_marked_in_words(run):
    html = _render(run)
    # alpha/c2 and beta/c3 both passed and failed across repeats.
    assert html.count("pass · flaky") == 2
    # A 1-1 split is not a majority, so those two fail along with alpha/c3.
    assert html.count(" · fail</small>") == 3


def test_judge_section_only_when_a_judge_ran(run):
    assert "Judge reliability" not in _render(run)
    for sample in run.samples:
        sample.scores.append(
            ScoreResult(
                scorer="judge",
                value=0.75,
                passed=True,
                meta={"judge_scores": [4, 4]},
                judge_input_tokens=50,
                judge_output_tokens=10,
            )
        )
    assert "Judge reliability" in _render(run)


def test_refusal_section_only_with_a_refusal_scorer(run):
    assert "<h2>Refusals</h2>" not in _render(run)
    outcomes = ["correct", "over-refusal", "correct"]
    for sample, outcome in zip(run.samples, outcomes * 4, strict=True):
        sample.scores.append(
            ScoreResult(
                scorer="refusal",
                value=1.0 if outcome == "correct" else 0.0,
                passed=outcome == "correct",
                meta={"should_refuse": False, "outcome": outcome, "behaviour": "complied"},
            )
        )
    html = _render(run)
    section = html[html.index("<h2>Refusals</h2>") :]
    # alpha's six samples are outcomes 1-6 of the cycle: two of them over-refusals.
    assert '<td class="num">2 <span class="ci">33%</span></td>' in section


def test_cli_report_writes_html_next_to_the_run(tmp_path, run):
    path = tmp_path / "run.json"
    save_run(run, path)
    base = tmp_path / "base.json"
    save_run(run, base)
    result = runner.invoke(app, ["report", str(path), "--baseline", str(base)])
    assert result.exit_code == 0, result.output
    html = (tmp_path / "run.html").read_text(encoding="utf-8")
    assert "vs base.json" in html


def test_cli_report_on_a_missing_file_exits_2(tmp_path):
    result = runner.invoke(app, ["report", str(tmp_path / "nope.json")])
    assert result.exit_code == 2


@pytest.mark.parametrize(
    ("low", "high", "expected"),
    [
        (0, 1, [0, 0.2, 0.4, 0.6, 0.8, 1.0]),
        (0, 0.37, [0, 0.1, 0.2, 0.3]),
        (-0.3, 0.3, [-0.2, 0, 0.2]),
        (5, 5, [5]),
    ],
)
def test_nice_ticks(low, high, expected):
    assert nice_ticks(low, high) == pytest.approx(expected)


def test_interval_chart_clamps_to_its_domain():
    svg = interval_chart(
        [IntervalRow(label="m", estimate=0.5, low=-2.0, high=3.0, value_text="x", title="t")],
        low=0,
        high=1,
        tick_format=str,
        aria="chart",
    )
    xs = [float(x) for x in re.findall(r'x[12]?="(-?[\d.]+)"', str(svg))]
    assert min(xs) >= 0
    assert 'role="img"' in str(svg)
    assert "<title>t</title>" in str(svg)


def test_heat_levels_cover_the_range():
    assert heat_level(0.0) == 0
    assert heat_level(1.0) == 8
    assert heat_level(0.5) == 4
    assert heat_level(None) is None
