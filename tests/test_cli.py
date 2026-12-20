import json

from typer.testing import CliRunner

from tests.factories import make_run
from yardstick.cli import app
from yardstick.results import load_run, save_run

runner = CliRunner()


def test_run_writes_a_run_file_and_prints_a_summary(suite_path, tmp_path):
    out = tmp_path / "run.json"
    result = runner.invoke(
        app, ["run", str(suite_path), "-o", str(out), "--cache-dir", str(tmp_path / "c")]
    )
    assert result.exit_code == 0, result.output
    assert "steady" in result.stdout
    assert "simulated" in result.stdout
    run = load_run(out)
    assert len(run.samples) == 24
    summary = json.loads(out.read_text(encoding="utf-8"))["summary"]
    assert {s["model"] for s in summary} == {"steady", "shaky"}


def test_run_options_override_the_suite(suite_path, tmp_path):
    out = tmp_path / "run.json"
    args = ["run", str(suite_path), "-o", str(out), "-m", "shaky", "--repeats", "2", "-j", "1"]
    result = runner.invoke(app, [*args, "--cache", "off"])
    assert result.exit_code == 0, result.output
    run = load_run(out)
    assert {s.model for s in run.samples} == {"shaky"}
    assert run.repeats == 2


def test_run_exits_1_when_a_model_misses_a_threshold(suite_path, tmp_path):
    text = suite_path.read_text(encoding="utf-8") + "thresholds: {score: 0.99}\n"
    suite_path.write_text(text, encoding="utf-8")
    result = runner.invoke(
        app, ["run", str(suite_path), "-o", str(tmp_path / "run.json"), "--cache", "off"]
    )
    assert result.exit_code == 1, result.output
    assert "threshold missed: shaky: score" in result.stdout
    assert "steady:" not in result.stdout
    assert (tmp_path / "run.json").exists()  # the run file is written either way


def test_bad_suite_exits_2_with_a_message(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: x\n", encoding="utf-8")
    result = runner.invoke(app, ["run", str(bad)])
    assert result.exit_code == 2
    assert "not a valid suite" in result.stderr
    assert "Traceback" not in result.output


def test_bad_cache_mode_is_rejected(suite_path):
    result = runner.invoke(app, ["run", str(suite_path), "--cache", "sometimes"])
    assert result.exit_code == 2


def _write(tmp_path, name, outcomes):
    path = tmp_path / name
    save_run(make_run(outcomes), path)
    return path


def test_compare_exit_codes(tmp_path):
    good = {"m": {f"c{i}": [0.9] for i in range(30)}}
    worse = {"m": {f"c{i}": [0.1] if i < 12 else [0.9] for i in range(30)}}
    base = _write(tmp_path, "base.json", good)
    same = _write(tmp_path, "same.json", good)
    regressed = _write(tmp_path, "worse.json", worse)

    ok = runner.invoke(app, ["compare", str(base), str(same)])
    assert ok.exit_code == 0, ok.output
    assert "no statistically significant regression" in ok.stdout

    bad = runner.invoke(
        app, ["compare", str(base), str(regressed), "--json", str(tmp_path / "c.json")]
    )
    assert bad.exit_code == 1
    assert "regression detected" in bad.stdout
    assert "m: 12 cases worse, 0 better (the 5 largest drops)" in bad.stdout
    assert bad.stdout.count("newly failing") == 5
    quiet = runner.invoke(app, ["compare", str(base), str(regressed), "--explain", "0"])
    assert "cases worse" not in quiet.stdout
    assert json.loads((tmp_path / "c.json").read_text(encoding="utf-8"))["metrics"][0]["regression"]

    improved = runner.invoke(app, ["compare", str(regressed), str(base)])
    assert improved.exit_code == 0

    lenient = runner.invoke(app, ["compare", str(base), str(regressed), "--min-effect", "0.5"])
    assert lenient.exit_code == 0


def test_compare_interval_option(tmp_path):
    base = _write(tmp_path, "base.json", {"m": {f"c{i}": [0.9] for i in range(12)}})
    cand = _write(tmp_path, "cand.json", {"m": {f"c{i}": [0.5 + i / 30] for i in range(12)}})
    out = tmp_path / "c.json"
    result = runner.invoke(
        app, ["compare", str(base), str(cand), "--interval", "percentile", "--json", str(out)]
    )
    assert result.exit_code in (0, 1), result.output
    assert json.loads(out.read_text(encoding="utf-8"))["interval"] == "percentile"
    bad = runner.invoke(app, ["compare", str(base), str(cand), "--interval", "wald"])
    assert bad.exit_code == 2


def test_old_run_files_without_an_interval_field_still_load(tmp_path):
    path = _write(tmp_path, "old.json", {"m": {"c": [1.0]}})
    data = json.loads(path.read_text(encoding="utf-8"))
    del data["interval"]
    path.write_text(json.dumps(data), encoding="utf-8")
    assert load_run(path).interval == "auto"


def test_compare_input_errors_exit_2(tmp_path):
    base = _write(tmp_path, "base.json", {"m": {"c": [1.0]}})
    missing = runner.invoke(app, ["compare", str(base), str(tmp_path / "nope.json")])
    assert missing.exit_code == 2
    assert "not found" in missing.stderr

    (tmp_path / "old.json").write_text('{"schema_version": 0}', encoding="utf-8")
    old = runner.invoke(app, ["compare", str(base), str(tmp_path / "old.json")])
    assert old.exit_code == 2
    assert "schema version 0" in old.stderr

    other = _write(tmp_path, "other.json", {"x": {"c": [1.0]}})
    disjoint = runner.invoke(app, ["compare", str(base), str(other)])
    assert disjoint.exit_code == 2


def test_version():
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.stdout.strip()
