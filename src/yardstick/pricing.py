from __future__ import annotations

from importlib import resources
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from yardstick.errors import SuiteError, describe


class Price(BaseModel):
    """USD per million tokens."""

    model_config = ConfigDict(extra="forbid")
    input: float = Field(ge=0)
    output: float = Field(ge=0)

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.input + output_tokens * self.output) / 1_000_000


class _PricingFile(BaseModel):
    models: dict[str, Price] = Field(default_factory=dict)


def _parse(text: str, origin: str) -> dict[str, Price]:
    try:
        return _PricingFile.model_validate(yaml.safe_load(text) or {}).models
    except yaml.YAMLError as exc:
        raise SuiteError(f"invalid pricing file {origin}: {exc}") from exc
    except ValidationError as exc:
        raise SuiteError(f"invalid pricing file {origin}:\n{describe(exc)}") from exc


def load_pricing(*overrides: Path | None) -> dict[str, Price]:
    """Bundled prices, then each override file on top (later files win)."""
    bundled = resources.files("yardstick").joinpath("pricing.yaml").read_text(encoding="utf-8")
    prices = _parse(bundled, "(bundled)")
    for path in overrides:
        if path is None:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError as exc:
            raise SuiteError(f"pricing file not found: {path}") from exc
        prices.update(_parse(text, str(path)))
    return prices
