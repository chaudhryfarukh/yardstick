"""Run generated Python against hidden tests in a subprocess.

What the sandbox does: a fresh temp directory as cwd, an interpreter in isolated mode
(-I) with an empty environment (so API keys in your shell aren't in os.environ), rlimits
on address space, CPU time, file size and open files, stdout/stderr sent to size-capped
files, and a wall-clock timeout that kills the whole process group.

What it does not do: it is not a security boundary. The code runs as your user, can
read anything you can read (including /proc/<parent>/environ), can open network
sockets, and can write a fake results file. If you score output from a model you don't
trust, run yardstick inside a container or VM with no credentials and no network.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import signal
import sys
import tempfile
from contextlib import AbstractAsyncContextManager, nullcontext
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, model_validator

from yardstick.scorers.base import BaseScorer, ScoreResult, ScoringContext

_FENCE = re.compile(r"```(?:python3?|py)?[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_OUTPUT_CAP = 1 << 24  # bytes the child may write to any single file, stdout included

# Runs inside the child. It applies the limits itself (instead of preexec_fn) because
# fork-then-exec from a process with threads is unsafe, and an asyncio program usually
# has a resolver thread somewhere.
_HARNESS = r"""
import ast, json, resource, sys

memory_bytes, cpu_seconds, file_cap, result_path = (
    int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
applied = []
for name, value in (("RLIMIT_AS", memory_bytes), ("RLIMIT_CPU", cpu_seconds),
                    ("RLIMIT_FSIZE", file_cap), ("RLIMIT_NOFILE", 64), ("RLIMIT_CORE", 0)):
    kind = getattr(resource, name, None)
    if kind is None:
        continue
    try:
        resource.setrlimit(kind, (value, value))
        applied.append(name)
    except (ValueError, OSError):
        pass

report = {"limits": applied, "load_error": None, "tests_error": None, "tests": []}

def short(exc):
    text = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
    return text if len(text) <= 300 else text[:297] + "..."

with open("tests.py", encoding="utf-8") as f:
    tests_source = f.read()
try:
    test_names = [n.name for n in ast.parse(tests_source).body
                  if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")]
except SyntaxError as exc:
    test_names = []
    report["tests_error"] = short(exc)

namespace = {"__name__": "solution"}
if report["tests_error"] is None:
    try:
        with open("solution.py", encoding="utf-8") as f:
            exec(compile(f.read(), "solution.py", "exec"), namespace)
    except BaseException as exc:
        report["load_error"] = short(exc)

if report["tests_error"] is None and report["load_error"] is None:
    try:
        exec(compile(tests_source, "tests.py", "exec"), namespace)
    except BaseException as exc:
        report["tests_error"] = short(exc)
    else:
        for name in test_names:
            try:
                namespace[name]()
            except BaseException as exc:
                report["tests"].append([name, False, short(exc)])
            else:
                report["tests"].append([name, True, ""])

with open(result_path, "w", encoding="utf-8") as f:
    json.dump(report, f)
"""

_SIGNALS = {
    signal.SIGKILL: "SIGKILL",
    signal.SIGXCPU: "SIGXCPU (CPU time limit)",
    signal.SIGXFSZ: "SIGXFSZ (file size limit)",
    signal.SIGSEGV: "SIGSEGV",
}


def _kill_group(pid: int) -> bool:
    """SIGKILL the sandbox's process group; False if it had already exited."""
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        # The harness's CPU limit is the same number of seconds as the wall-clock
        # timeout, so a busy loop can be killed by SIGXCPU, and reaped, just before the
        # timeout fires. Its own exit status says what happened.
        return False
    return True


def extract_code(text: str) -> str:
    """The longest fenced code block, or the whole output if there is no fence."""
    blocks = _FENCE.findall(text)
    return max(blocks, key=len) if blocks else text


def _tail(path: Path, limit: int = 400) -> str:
    try:
        data = path.read_bytes()[-limit:]
    except OSError:
        return ""
    return data.decode("utf-8", errors="replace").strip()


class CodeExecution(BaseScorer):
    """Fraction of hidden `test_*` functions in `expected.tests` that pass."""

    type: Literal["code"] = "code"
    key: str = "tests"
    timeout_s: float = Field(10.0, gt=0, le=600)
    memory_mb: int = Field(512, ge=64)
    python: str | None = None

    @model_validator(mode="after")
    def _posix_only(self) -> CodeExecution:
        if os.name != "posix":
            raise ValueError("the code scorer needs a POSIX system (it relies on rlimits)")
        return self

    async def score(self, output: str, ctx: ScoringContext) -> ScoreResult | None:
        tests = ctx.case.expected.get(self.key)
        if not tests:
            return None
        slots: AbstractAsyncContextManager[Any] = ctx.code_slots or nullcontext()
        async with slots:
            return await self._execute(extract_code(output), str(tests))

    async def _execute(self, code: str, tests: str) -> ScoreResult:
        with tempfile.TemporaryDirectory(prefix="yardstick-", ignore_cleanup_errors=True) as tmp:
            workdir = Path(tmp)
            (workdir / "solution.py").write_text(code, encoding="utf-8")
            (workdir / "tests.py").write_text(tests, encoding="utf-8")
            (workdir / "harness.py").write_text(_HARNESS, encoding="utf-8")
            result_path = workdir / "result.json"
            stdout_path, stderr_path = workdir / "stdout.txt", workdir / "stderr.txt"

            with stdout_path.open("wb") as out, stderr_path.open("wb") as err:
                proc = await asyncio.create_subprocess_exec(
                    self.python or sys.executable,
                    "-I",
                    "-B",
                    "harness.py",
                    str(self.memory_mb * 1024 * 1024),
                    str(max(1, math.ceil(self.timeout_s))),
                    str(_OUTPUT_CAP),
                    str(result_path),
                    cwd=workdir,
                    env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "LANG": "C.UTF-8"},
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=out,
                    stderr=err,
                    start_new_session=True,
                )
                try:
                    await asyncio.wait_for(proc.wait(), timeout=self.timeout_s)
                except TimeoutError:
                    killed = _kill_group(proc.pid)
                    await proc.wait()
                    if killed:
                        return self.result(0.0, False, f"timed out after {self.timeout_s:g}s")

            return self._interpret(proc.returncode, result_path, stderr_path)

    def _interpret(self, returncode: int | None, result_path: Path, stderr: Path) -> ScoreResult:
        if returncode is not None and returncode < 0:
            try:
                sig = signal.Signals(-returncode)
            except ValueError:
                return self.result(0.0, False, f"killed by signal {-returncode}")
            return self.result(0.0, False, f"killed by {_SIGNALS.get(sig, sig.name)}")
        try:
            report = json.loads(result_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            tail = _tail(stderr)
            detail = f"exited with code {returncode} before reporting results"
            return self.result(0.0, False, f"{detail}: {tail}" if tail else detail)

        if report["tests_error"]:
            return self.failure(f"hidden tests are broken: {report['tests_error']}")
        if report["load_error"]:
            return self.result(0.0, False, f"solution failed to load: {report['load_error']}")
        tests: list[list[Any]] = report["tests"]
        if not tests:
            return self.failure("hidden tests define no test_ functions")
        passed = sum(1 for _, ok, _ in tests if ok)
        failures = [f"{name}: {msg}" for name, ok, msg in tests if not ok]
        return self.result(
            passed / len(tests),
            passed == len(tests),
            "; ".join(failures[:3]),
            tests_passed=passed,
            tests_total=len(tests),
            limits=report["limits"],
        )
