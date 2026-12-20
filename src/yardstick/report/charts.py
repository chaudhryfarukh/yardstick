"""Inline SVG charts for the HTML report.

Hand-written SVG rather than a plotting library: the report has to be one file with no
scripts or CDN links, and three small chart types don't justify a dependency. Colours
are CSS variables defined in the template, so dark mode is a stylesheet concern.
Hover text comes from <title> elements; every number is also in a table on the page.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from html import escape

from markupsafe import Markup

WIDTH = 980
LABEL_W = 210
VALUE_W = 230
ROW_H = 30
TOP = 10
AXIS_H = 30


@dataclass(frozen=True)
class IntervalRow:
    label: str
    estimate: float
    low: float
    high: float
    value_text: str
    title: str
    tone: str = "series"  # series | bad | good


@dataclass(frozen=True)
class RangeRow:
    label: str
    first: float
    second: float
    value_text: str
    title: str


def nice_ticks(low: float, high: float, max_ticks: int = 5) -> list[float]:
    span = high - low
    if span <= 0:
        return [low]
    raw = span / max_ticks
    magnitude = 10 ** math.floor(math.log10(raw))
    step = next(m * magnitude for m in (1, 2, 2.5, 5, 10) if m * magnitude >= raw)
    first = math.ceil(low / step - 1e-9) * step
    ticks = []
    value = first
    while value <= high + 1e-9:
        ticks.append(round(value, 10))
        value += step
    return ticks


def _scale(low: float, high: float) -> Callable[[float], float]:
    x0, x1 = LABEL_W, WIDTH - VALUE_W

    def to_x(value: float) -> float:
        clamped = min(max(value, low), high)
        return x0 + (clamped - low) / (high - low) * (x1 - x0)

    return to_x


def _frame(
    rows: int, low: float, high: float, tick_format: Callable[[float], str], aria: str
) -> tuple[list[str], Callable[[float], float]]:
    height = TOP + rows * ROW_H + AXIS_H
    to_x = _scale(low, high)
    plot_bottom = TOP + rows * ROW_H
    parts = [
        f'<svg class="chart" viewBox="0 0 {WIDTH} {height}" width="{WIDTH}" '
        f'height="{height}" role="img" aria-label="{escape(aria)}">'
    ]
    for tick in nice_ticks(low, high):
        x = to_x(tick)
        parts.append(
            f'<line class="grid" x1="{x:.1f}" x2="{x:.1f}" y1="{TOP}" y2="{plot_bottom}"/>'
        )
        parts.append(
            f'<text class="tick" x="{x:.1f}" y="{plot_bottom + 18}" text-anchor="middle">'
            f"{escape(tick_format(tick))}</text>"
        )
    parts.append(
        f'<line class="axis" x1="{LABEL_W}" x2="{WIDTH - VALUE_W}" '
        f'y1="{plot_bottom}" y2="{plot_bottom}"/>'
    )
    return parts, to_x


def _row_shell(i: int, label: str, title: str, value_text: str) -> tuple[str, float]:
    y = TOP + i * ROW_H + ROW_H / 2
    shell = (
        f'<g class="row"><title>{escape(title)}</title>'
        f'<rect class="hit" x="0" y="{y - ROW_H / 2:.1f}" width="{WIDTH}" height="{ROW_H}"/>'
        f'<text class="label" x="{LABEL_W - 14}" y="{y:.1f}" text-anchor="end" '
        f'dominant-baseline="middle">{escape(label)}</text>'
        f'<text class="value" x="{WIDTH - VALUE_W + 14}" y="{y:.1f}" '
        f'dominant-baseline="middle">{escape(value_text)}</text>'
    )
    return shell, y


def interval_chart(
    rows: Sequence[IntervalRow],
    *,
    low: float,
    high: float,
    tick_format: Callable[[float], str],
    aria: str,
    reference: float | None = None,
) -> Markup:
    """Dot-and-whisker chart: one row per item, a dot at the estimate, a line for the CI."""
    parts, to_x = _frame(len(rows), low, high, tick_format, aria)
    if reference is not None:
        x = to_x(reference)
        parts.append(
            f'<line class="reference" x1="{x:.1f}" x2="{x:.1f}" y1="{TOP - 4}" '
            f'y2="{TOP + len(rows) * ROW_H}"/>'
        )
    for i, row in enumerate(rows):
        shell, y = _row_shell(i, row.label, row.title, row.value_text)
        parts.append(shell)
        parts.append(
            f'<line class="whisker {row.tone}" x1="{to_x(row.low):.1f}" x2="{to_x(row.high):.1f}" '
            f'y1="{y:.1f}" y2="{y:.1f}"/>'
        )
        parts.append(
            f'<circle class="dot {row.tone}" cx="{to_x(row.estimate):.1f}" cy="{y:.1f}" r="5"/>'
        )
        parts.append("</g>")
    parts.append("</svg>")
    return Markup("".join(parts))


def range_chart(
    rows: Sequence[RangeRow],
    *,
    tick_format: Callable[[float], str],
    aria: str,
) -> Markup:
    """Dumbbell chart from `first` to `second` (here: p50 to p95 latency)."""
    high = max((r.second for r in rows), default=1.0) * 1.1 or 1.0
    ticks = nice_ticks(0, high)
    high = max(high, ticks[-1])
    parts, to_x = _frame(len(rows), 0.0, high, tick_format, aria)
    for i, row in enumerate(rows):
        shell, y = _row_shell(i, row.label, row.title, row.value_text)
        parts.append(shell)
        parts.append(
            f'<line class="span" x1="{to_x(row.first):.1f}" x2="{to_x(row.second):.1f}" '
            f'y1="{y:.1f}" y2="{y:.1f}"/>'
        )
        parts.append(f'<circle class="dot p50" cx="{to_x(row.first):.1f}" cy="{y:.1f}" r="5"/>')
        parts.append(f'<circle class="dot p95" cx="{to_x(row.second):.1f}" cy="{y:.1f}" r="5"/>')
        parts.append("</g>")
    parts.append("</svg>")
    return Markup("".join(parts))


# Sequential blue steps used by the per-case heatmap. Step 450 is skipped: neither white
# nor near-black text reaches 4.5:1 on it.
HEAT_STEPS = 9


def heat_level(value: float | None) -> int | None:
    if value is None or math.isnan(value):
        return None
    return round(min(max(value, 0.0), 1.0) * (HEAT_STEPS - 1))
