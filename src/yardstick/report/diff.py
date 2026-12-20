"""Word-level diffs of two outputs, as escaped HTML, for the flipped-cases section."""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass

from markupsafe import Markup, escape

from yardstick.compare import CaseChange
from yardstick.results import RunResult, Sample

# Words (any script: \w is Unicode-aware, so Arabic words stay whole), runs of
# whitespace, and single punctuation marks. Whitespace is kept as tokens so the two
# sides can be reassembled exactly.
_TOKEN = re.compile(r"\s+|\w+|[^\w\s]")


def word_diff(before: str, after: str) -> tuple[Markup, Markup]:
    """`before` with removed words in <del>, `after` with added words in <ins>."""
    old, new = _TOKEN.findall(before), _TOKEN.findall(after)
    left: list[str] = []
    right: list[str] = []
    matcher = difflib.SequenceMatcher(a=old, b=new, autojunk=False)
    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        removed, added = escape("".join(old[i1:i2])), escape("".join(new[j1:j2]))
        if op == "equal":
            left.append(removed)
            right.append(added)
            continue
        if removed:
            left.append(Markup("<del>{}</del>").format(removed))
        if added:
            right.append(Markup("<ins>{}</ins>").format(added))
    return Markup("").join(left), Markup("").join(right)


@dataclass
class FlippedCase:
    change: CaseChange
    before: Sample
    after: Sample
    before_html: Markup
    after_html: Markup

    def moved(self, top: int = 3) -> list[tuple[str, float]]:
        """The scorers that moved most in the direction of the flip.

        Deltas that would print as 0.00 are left out; they explain nothing.
        """
        sign = -1.0 if self.change.flip == "newly failing" else 1.0
        moved = [(name, d) for name, d in self.change.scorers.items() if abs(d) >= 0.005]
        return sorted(moved, key=lambda item: -sign * item[1])[:top]


def _representative(samples: list[Sample], passed: bool) -> Sample | None:
    # A repeat whose own verdict matches the case's, so the pair shows the flip itself.
    matching = [s for s in samples if s.ok and s.passed is passed]
    return min(matching, key=lambda s: s.repeat) if matching else None


def flipped_cases(
    baseline: RunResult, run: RunResult, changes: list[CaseChange], *, limit: int, max_chars: int
) -> dict[str, list[FlippedCase]]:
    """Per model, the cases whose verdict changed: newly failing first, worst first."""
    out: dict[str, list[FlippedCase]] = {}
    for change in sorted(changes, key=lambda c: (c.flip != "newly failing", c.delta)):
        if change.flip is None or len(out.get(change.model, [])) >= limit:
            continue
        old = [s for s in baseline.samples if s.model == change.model and s.case == change.case]
        new = [s for s in run.samples if s.model == change.model and s.case == change.case]
        before = _representative(old, change.base_passed)
        after = _representative(new, change.candidate_passed)
        if before is None or after is None:
            continue
        left, right = word_diff(before.output[:max_chars], after.output[:max_chars])
        out.setdefault(change.model, []).append(FlippedCase(change, before, after, left, right))
    return out
