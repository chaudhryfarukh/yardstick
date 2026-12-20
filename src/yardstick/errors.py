"""Error types. Anything deriving from YardstickError is shown to the user without a traceback."""

from pydantic import ValidationError


class YardstickError(Exception):
    pass


class SuiteError(YardstickError):
    """The suite file is invalid or refers to something that does not exist."""


class RunFileError(YardstickError):
    """A run JSON file is missing, malformed, or from an incompatible version."""


class ProviderError(YardstickError):
    """A model call failed.

    `retryable` marks transient failures (rate limits, 5xx, timeouts). `fatal` marks
    failures that will hit every call the same way (bad credentials, unknown model),
    so the run should stop instead of recording hundreds of identical errors.
    """

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        retryable: bool = False,
        fatal: bool = False,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.retryable = retryable
        self.fatal = fatal
        self.retry_after = retry_after


class CacheMissError(YardstickError):
    """Raised in cache-only mode when a response was never recorded."""


def describe(exc: ValidationError) -> str:
    """One indented line per problem, with its location; no pydantic boilerplate."""
    lines = []
    for error in exc.errors(include_url=False):
        where = ".".join(str(part) for part in error["loc"]) or "(top level)"
        lines.append(f"  {where}: {error['msg']}")
    return "\n".join(lines)
