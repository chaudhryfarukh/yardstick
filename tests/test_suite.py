import textwrap

import pytest

from yardstick.errors import SuiteError
from yardstick.scorers.text import ExactMatch
from yardstick.suite import load_suite

BASE = """
name: capitals
prompt:
  system: You answer in {{ lang }}.
  template: "What is the capital of {{ country }}?"
models:
  - provider: anthropic
    model: claude-sonnet-5-5
    params: {effort: low}
  - id: local
    provider: openai
    model: qwen2.5:7b
    base_url: http://localhost:11434/v1
    params: {temperature: 0}
params: {max_tokens: 200}
scorers:
  - type: exact
    normalize: [nfkc, casefold, whitespace]
cases:
  - id: fr
    vars: {country: France, lang: English}
    expected: {output: Paris}
  - id: sa
    vars: {country: السعودية, lang: العربية}
    expected: {output: الرياض}
"""


def write(tmp_path, text, name="suite.yaml"):
    path = tmp_path / name
    path.write_text(textwrap.dedent(text), encoding="utf-8")
    return path


def test_load_and_render(tmp_path):
    suite = load_suite(write(tmp_path, BASE))
    assert [m.label for m in suite.models] == ["claude-sonnet-5-5", "local"]
    assert suite.params_for(suite.models[0]) == {"max_tokens": 200, "effort": "low"}
    assert suite.params_for(suite.models[1]) == {"max_tokens": 200, "temperature": 0}
    assert isinstance(suite.scorers[0], ExactMatch)
    assert suite.render(suite.cases[1]) == (
        "You answer in العربية.",
        "What is the capital of السعودية?",
    )
    assert len(suite.source_hash) == 16
    assert suite.resolve("x.yaml") == (tmp_path / "x.yaml").resolve()


def test_hash_changes_when_the_prompt_changes(tmp_path):
    a = load_suite(write(tmp_path, BASE, "a.yaml"))
    b = load_suite(write(tmp_path, BASE.replace("What is", "Name"), "b.yaml"))
    assert a.source_hash != b.source_hash


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda s: s.replace("id: sa", "id: fr"), "duplicate case id: fr"),
        (lambda s: s.replace("type: exact", "type: fuzzy"), "scorers.0"),
        (
            lambda s: s.replace(
                "type: exact\n    normalize: [nfkc, casefold, whitespace]",
                "type: judge\n    rubric: correct?",
            ),
            "need a judge",
        ),
        (lambda s: s.replace("repeats", "x") + "repeats: 0\n", "repeats"),
        (lambda s: s.replace("{{ country }}?", "{{ country ?"), "prompt template"),
        (lambda s: s + "temprature: 0\n", "temprature"),
        (lambda s: s.replace("provider: anthropic", "provider: gemini"), "models.0.provider"),
        (lambda s: s + "interval: wald\n", "interval"),
        (lambda s: s + "thresholds: {score: 80}\n", "thresholds.score"),
        (lambda s: s + "thresholds: {pass: 0.8}\n", "thresholds.pass"),
    ],
)
def test_validation_errors_point_at_the_problem(tmp_path, edit, message):
    with pytest.raises(SuiteError, match=message):
        load_suite(write(tmp_path, edit(BASE)))


def test_a_model_can_replace_the_suite_thresholds(tmp_path):
    text = BASE.replace(
        "    params: {temperature: 0}\n",
        "    params: {temperature: 0}\n    thresholds: {pass_rate: 0.5}\n",
    )
    suite = load_suite(write(tmp_path, text + "thresholds: {score: 0.9, pass_rate: 0.95}\n"))
    sonnet = suite.thresholds_for("claude-sonnet-5-5")
    local = suite.thresholds_for("local")
    assert sonnet is not None
    assert local is not None
    assert (sonnet.score, sonnet.pass_rate) == (0.9, 0.95)
    assert (local.score, local.pass_rate) == (None, 0.5)


def test_missing_template_variable_names_the_case(tmp_path):
    suite = load_suite(write(tmp_path, BASE.replace("vars: {country: France, lang: English}",
                                                    "vars: {lang: English}")))  # fmt: skip
    with pytest.raises(SuiteError, match=r"case 'fr'.*country"):
        suite.render(suite.cases[0])


def test_cases_from_jsonl(tmp_path):
    (tmp_path / "cases.jsonl").write_text(
        '{"id": "a", "vars": {"country": "Oman", "lang": "English"}}\n\n'
        '{"id": "b", "vars": {"country": "Qatar", "lang": "English"}}\n',
        encoding="utf-8",
    )
    head = BASE.split("cases:")[0]
    suite = load_suite(write(tmp_path, head + "cases: cases.jsonl\n"))
    assert [c.id for c in suite.cases] == ["a", "b"]


def test_unreadable_inputs(tmp_path):
    with pytest.raises(SuiteError, match="not found"):
        load_suite(tmp_path / "nope.yaml")
    with pytest.raises(SuiteError, match="invalid YAML"):
        load_suite(write(tmp_path, "name: [unclosed"))
    with pytest.raises(SuiteError, match="mapping"):
        load_suite(write(tmp_path, "- just\n- a list\n"))
