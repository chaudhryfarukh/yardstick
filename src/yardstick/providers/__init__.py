from __future__ import annotations

from typing import TYPE_CHECKING

from yardstick.providers.base import Completion, Provider, Request
from yardstick.spec import ModelSpec

if TYPE_CHECKING:
    from yardstick.providers.fake import FakeScript


def build_provider(spec: ModelSpec, *, fake_script: FakeScript | None = None) -> Provider:
    # Imported here so a fake-only run never loads the Anthropic SDK, and so the fake
    # provider (which reads the judge prompts) doesn't create an import cycle.
    match spec.provider:
        case "anthropic":
            from yardstick.providers.claude import ClaudeProvider

            return ClaudeProvider(spec)
        case "openai":
            from yardstick.providers.openai_compat import OpenAICompatProvider

            return OpenAICompatProvider(spec)
        case "fake":
            from yardstick.providers.fake import FakeProvider, FakeScript

            return FakeProvider(fake_script or FakeScript())


__all__ = ["Completion", "Provider", "Request", "build_provider"]
