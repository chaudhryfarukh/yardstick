import asyncio
import time

import pytest

from tests.conftest import make_ctx, score
from yardstick.scorers.code import CodeExecution, extract_code

TESTS = """
def test_basic():
    assert slugify("Hello World") == "hello-world"

def test_punctuation():
    assert slugify("Hi, there!") == "hi-there"

def test_empty():
    assert slugify("") == ""
"""

GOOD = """
import re

def slugify(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
"""


def scorer(**kwargs):
    return CodeExecution(type="code", **{"timeout_s": 5, **kwargs})


async def test_passing_solution_in_a_fence():
    output = f"Here you go:\n```python\n{GOOD}\n```\nThis handles punctuation too."
    result = await score(scorer(), output, make_ctx({"tests": TESTS}))
    assert result.value == 1.0
    assert result.passed
    assert result.meta["tests_total"] == 3
    assert "RLIMIT_AS" in result.meta["limits"]


async def test_partial_credit_and_failure_detail():
    naive = "def slugify(text):\n    return text.lower().replace(' ', '-')\n"
    result = await score(scorer(), naive, make_ctx({"tests": TESTS}))
    assert result.value == pytest.approx(2 / 3)
    assert not result.passed
    assert "test_punctuation" in result.detail
    # A bare assert has no message; the detail shouldn't end in a dangling colon.
    assert "test_punctuation: AssertionError" in result.detail
    assert "AssertionError:" not in result.detail


async def test_syntax_error_is_a_model_failure():
    result = await score(scorer(), "def slugify(:\n", make_ctx({"tests": TESTS}))
    assert result.value == 0.0
    assert result.error is None
    assert "SyntaxError" in result.detail


async def test_broken_hidden_tests_are_a_scorer_error():
    result = await score(scorer(), GOOD, make_ctx({"tests": "def test_x(:\n"}))
    assert result.error is not None
    assert "hidden tests are broken" in result.error


async def test_busy_loop_is_stopped():
    code = "def slugify(text):\n    while True:\n        pass\n"
    started = time.monotonic()
    result = await score(scorer(timeout_s=1.5), code, make_ctx({"tests": TESTS}))
    assert time.monotonic() - started < 5
    assert result.value == 0.0
    assert "SIGXCPU" in result.detail or "timed out" in result.detail


async def test_sleeping_code_hits_the_wall_clock_timeout():
    code = "import time\ndef slugify(text):\n    time.sleep(30)\n"
    result = await score(scorer(timeout_s=1), code, make_ctx({"tests": TESTS}))
    assert result.detail == "timed out after 1s"


async def test_a_process_that_exits_at_the_deadline_is_not_an_error(monkeypatch):
    # Simulates the race seen in CI: the timeout fires, but the process group is
    # already gone by the time it is killed. The real exit status is reported.
    def gone(pid, sig):
        raise ProcessLookupError(3, "No such process")

    monkeypatch.setattr("yardstick.scorers.code.os.killpg", gone)
    code = "import time\ntime.sleep(1.5)\n" + GOOD
    result = await score(scorer(timeout_s=1), code, make_ctx({"tests": TESTS}))
    assert result.error is None
    assert result.passed


async def test_memory_limit_turns_a_huge_allocation_into_a_failure():
    code = "def slugify(text):\n    return bytearray(4 * 1024 ** 3)\n"
    result = await score(scorer(memory_mb=256), code, make_ctx({"tests": TESTS}))
    assert result.value == 0.0
    assert "MemoryError" in result.detail


async def test_main_guard_does_not_run_and_stdin_is_closed():
    code = GOOD + "\nif __name__ == '__main__':\n    input('blocking?')\n"
    result = await score(scorer(), code, make_ctx({"tests": TESTS}))
    assert result.passed


async def test_tests_written_by_the_model_are_ignored():
    code = GOOD + "\ndef test_mine():\n    assert False\n"
    result = await score(scorer(), code, make_ctx({"tests": TESTS}))
    assert result.passed
    assert result.meta["tests_total"] == 3


async def test_hard_exit_before_reporting():
    code = "import os\nos._exit(3)\n"
    result = await score(scorer(), code, make_ctx({"tests": TESTS}))
    assert result.value == 0.0
    assert "exited with code 3" in result.detail


async def test_environment_is_not_inherited(monkeypatch):
    monkeypatch.setenv("YARDSTICK_FAKE_SECRET", "sk-should-not-leak")
    code = "import os\nSEEN = os.environ.get('YARDSTICK_FAKE_SECRET')\n"
    tests = "def test_no_secret():\n    assert SEEN is None\n"
    result = await score(scorer(), code, make_ctx({"tests": tests}))
    assert result.passed


async def test_runaway_output_is_capped():
    code = "import sys\nwhile True:\n    sys.stdout.write('x' * 65536)\n"
    result = await score(scorer(timeout_s=5), code, make_ctx({"tests": TESTS}))
    assert result.value == 0.0
    # CPython ignores SIGXFSZ, so hitting the cap surfaces as EFBIG on write.
    assert "File too large" in result.detail


async def test_concurrency_is_bounded_by_slots():
    slots = asyncio.Semaphore(2)
    ctx = make_ctx({"tests": TESTS}, code_slots=slots)
    results = await asyncio.gather(*(score(scorer(), GOOD, ctx) for _ in range(5)))
    assert all(r.passed for r in results)


def test_extract_code_prefers_the_longest_block():
    text = "```python\nprint(1)\n```\nand the solution:\n```py\ndef f():\n    return 42\n```"
    assert extract_code(text).strip() == "def f():\n    return 42"
    assert extract_code("def f(): pass") == "def f(): pass"


async def test_not_applicable_without_tests():
    assert await scorer().score(GOOD, make_ctx({})) is None
