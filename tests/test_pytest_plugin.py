import textwrap

import pytest

# pytester's in-process runs unload every module first imported inside them, and numpy
# refuses to be imported twice in one process. Load what the plugin uses up front.
import yardstick.runner
import yardstick.summary  # noqa: F401
from tests.conftest import ARITHMETIC_FAKE, ARITHMETIC_SUITE


@pytest.fixture
def project(pytester):
    """A pytest project with the arithmetic suite next to its tests."""
    suite = ARITHMETIC_SUITE + "thresholds: {score: 0.99}\n"
    pytester.path.joinpath("suite.yaml").write_text(textwrap.dedent(suite), encoding="utf-8")
    pytester.path.joinpath("fake.yaml").write_text(
        textwrap.dedent(ARITHMETIC_FAKE), encoding="utf-8"
    )
    return pytester


def run(pytester, *args):
    cache = str(pytester.path / ".cache")
    return pytester.runpytest("-p", "no:asyncio", "--yardstick-cache-dir", cache, *args)


def test_each_model_becomes_a_test_that_checks_the_thresholds(project):
    result = run(project, "--yardstick", "suite.yaml", "-v")
    result.assert_outcomes(passed=1, failed=1)
    result.stdout.fnmatch_lines(
        [
            "*suite.yaml::steady PASSED*",
            "*suite.yaml::shaky FAILED*",
            "shaky: score 0.* is below 0.99",
        ]
    )


def test_suite_items_can_be_selected_with_k(project):
    result = run(project, "--yardstick", "suite.yaml", "-k", "steady")
    result.assert_outcomes(passed=1, deselected=1)


def test_a_missing_or_invalid_suite_is_a_usage_error(project):
    result = run(project, "--yardstick", "nope.yaml")
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    result.stderr.fnmatch_lines(["*--yardstick nope.yaml: no such file*"])

    project.path.joinpath("bad.yaml").write_text("name: x\n", encoding="utf-8")
    result = run(project, "--yardstick", "bad.yaml")
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    result.stderr.fnmatch_lines(["*not a valid suite*"])


def test_marked_tests_share_one_run_of_the_suite(project):
    project.makepyfile(
        """
        import pytest

        seen = []

        @pytest.mark.yardstick("suite.yaml", models=["steady"])
        def test_steady(yardstick_run):
            seen.append(yardstick_run)
            assert yardstick_run.summary("steady").pass_rate.estimate == 1.0
            yardstick_run.assert_thresholds()

        @pytest.mark.yardstick("suite.yaml", models=["steady"])
        def test_same_run(yardstick_run):
            assert yardstick_run is seen[0]
            assert len(yardstick_run.run.samples) == 12

        @pytest.mark.yardstick("suite.yaml")
        def test_shaky_misses(yardstick_run):
            assert yardstick_run.misses("steady") == []
            with pytest.raises(AssertionError, match="shaky: score"):
                yardstick_run.assert_thresholds()
        """
    )
    run(project).assert_outcomes(passed=3)


def test_fixture_misuse_fails_with_a_message(project):
    project.makepyfile(
        """
        import pytest

        def test_unmarked(yardstick_run):
            pass

        @pytest.mark.yardstick("suite.yaml", fast=True)
        def test_unknown_option(yardstick_run):
            pass

        @pytest.mark.yardstick("missing.yaml")
        def test_missing_suite(yardstick_run):
            pass
        """
    )
    result = run(project)
    result.assert_outcomes(errors=3)
    result.stdout.fnmatch_lines(
        [
            "*needs @pytest.mark.yardstick(<suite path>)*",
            "*unknown yardstick marker options: fast*",
            "*yardstick: suite file not found*",
        ]
    )
