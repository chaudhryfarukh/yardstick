"""The YAML examples in docs/ must stay valid suite fragments."""

import re
from pathlib import Path

import pytest
import yaml
from pydantic import TypeAdapter

from yardstick.scorers import Scorer
from yardstick.spec import Case

DOCS = Path(__file__).parent.parent / "docs"
_BLOCK = re.compile(r"```yaml\n(.*?)```", re.DOTALL)
_SCORER = TypeAdapter(Scorer)


def _blocks() -> list[tuple[str, str]]:
    found = []
    for path in sorted(DOCS.glob("*.md")):
        for number, block in enumerate(_BLOCK.findall(path.read_text(encoding="utf-8")), 1):
            found.append((f"{path.name}#{number}", block))
    return found


def test_the_docs_have_yaml_examples():
    assert len(_blocks()) >= 8


@pytest.mark.parametrize(("where", "block"), _blocks(), ids=[w for w, _ in _blocks()])
def test_yaml_example_is_a_valid_fragment(where, block):
    data = yaml.safe_load(block)
    assert set(data) <= {"scorers", "cases"}, where
    for scorer in data.get("scorers", []):
        _SCORER.validate_python(scorer)
    for case in data.get("cases", []):
        Case.model_validate(case)
