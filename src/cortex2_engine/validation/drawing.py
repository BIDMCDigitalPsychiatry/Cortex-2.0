"""Draws plain charts as SVG, without a plotting library.

The package has no plotting dependency, and SVG written here is the same on every
machine: equal tables give equal files. Colours are a set that was checked for colour
vision deficiency; every colour is also named in a legend.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from xml.sax.saxutils import escape

SURFACE, INK, SOFT = "#ffffff", "#191919", "#666666"
GRID, RULE = "#e6e6e6", "#b5b5b5"
#: Three colours that stay apart in any pair.
SERIES = ("#257de0", "#f47230", "#00b894")
#: One hue from light to dark, for ordered steps and for shares.
STEPS = ("#84b9f3", "#338ced", "#1b64be", "#0e3d7e")
SHADES = ("#eef5fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac")
SHADES += ("#0e3d7e",)
SHAPES = ("circle", "square", "diamond")
FONT = "Helvetica, Arial, sans-serif"


def width_of(text: str, size: float = 12) -> float:
    """About how wide a text is; a little too much rather than too little."""
    return sum(0.34 if c in "iljtf.,:;|' " else 0.6 for c in text) * size


def number(value: float) -> str:
    """A number for an axis or a label."""
    if value == 0:
        return "0"
    size = abs(value)
    if size >= 10_000 or size < 0.0001:
        return f"{value:.3g}"
    digits = max(0, 2 - math.floor(math.log10(size)))
    text = f"{value:,.{digits}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def ticks(low: float, high: float, n: int = 5) -> list[float]:
    """Round numbers that enclose a range. The first and last are never the same."""
    size = max(abs(low), abs(high))
    if not high - low > 1e-9 * max(size, 0.1):  # One value, but for rounding.
        spread = size if size > 1e-9 else 1.0
        low, high = low - spread / 2, high + spread / 2
    raw = (high - low) / n
    size = 10 ** math.floor(math.log10(raw))
    step = next(m * size for m in (1, 2, 2.5, 5, 10) if m * size >= raw * 0.999)
    first, last = math.floor(low / step + 1e-9), math.ceil(high / step - 1e-9)
    return [round(i * step, 12) for i in range(first, last + 1)]


class Canvas:
    """Collects marks and writes them as one SVG document."""

    def __init__(self, width: float, height: float, label: str):
        self.width, self.height, self.label = width, height, label
        self._parts: list[str] = []

    def _add(self, text: str) -> None:
        self._parts.append(text)

    def line(self, x1, y1, x2, y2, colour=RULE, width=1.0, dash: str = "") -> None:
        dashed = f' stroke-dasharray="{dash}"' if dash else ""
        self._add(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{colour}" stroke-width="{width:g}" stroke-linecap="round"'
            f"{dashed}/>"
        )

    def path(self, points: Iterable[tuple[float, float]], colour, width=2.0) -> None:
        text = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
        self._add(
            f'<polyline points="{text}" fill="none" stroke="{colour}" '
            f'stroke-width="{width:g}" stroke-linejoin="round" stroke-linecap="round"/>'
        )

    def rect(self, x, y, width, height, colour, radius=0.0) -> None:
        self._add(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(width, 0):.1f}" '
            f'height="{max(height, 0):.1f}" fill="{colour}" rx="{radius:g}"/>'
        )

    def mark(self, x, y, colour, shape="circle", size=5.0, hollow=False) -> None:
        """A marker with a ring of the surface around it."""
        fill, edge = (SURFACE, colour) if hollow else (colour, SURFACE)
        style = f'fill="{fill}" stroke="{edge}" stroke-width="2"'
        if shape == "circle":
            self._add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{size:g}" {style}/>')
        elif shape == "square":
            s = size * 0.9
            self._add(
                f'<rect x="{x - s:.1f}" y="{y - s:.1f}" width="{2 * s:.1f}" '
                f'height="{2 * s:.1f}" {style}/>'
            )
        else:
            s = size * 1.25
            points = f"{x:.1f},{y - s:.1f} {x + s:.1f},{y:.1f} "
            points += f"{x:.1f},{y + s:.1f} {x - s:.1f},{y:.1f}"
            self._add(f'<polygon points="{points}" {style}/>')

    def text(self, x, y, text, anchor="start", size=12, colour=INK, turn=0, bold=False):
        turned = f' transform="rotate({turn} {x:.1f} {y:.1f})"' if turn else ""
        weight = ' font-weight="600"' if bold else ""
        self._add(
            f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" '
            f'font-size="{size:g}" fill="{colour}"{weight}{turned}>'
            f"{escape(str(text))}</text>"
        )

    def crosses(self, x, y, width, height) -> None:
        """Marks a cell in which nothing is known."""
        self.rect(x, y, width, height, "#f3f3f3")
        self.line(x + 4, y + height - 4, x + width - 4, y + 4, SOFT, 1)

    def svg(self) -> str:
        head = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width:g}" '
            f'height="{self.height:g}" viewBox="0 0 {self.width:g} {self.height:g}" '
            f'role="img" aria-label="{escape(self.label, {chr(34): "&quot;"})}" '
            f'font-family="{FONT}">'
        )
        back = f'<rect width="100%" height="100%" fill="{SURFACE}"/>'
        return "\n".join([head, back, *self._parts, "</svg>"]) + "\n"


class Plot:
    """One plotting area with two linear axes."""

    def __init__(self, canvas: Canvas, box, x_ticks, y_ticks, x_text=None, y_text=None):
        self.canvas = canvas
        self.left, self.top, self.right, self.bottom = box
        self.x_ticks, self.y_ticks = list(x_ticks), list(y_ticks)
        self.x_text = x_text or number
        self.y_text = y_text or number

    def x(self, value: float) -> float:
        low, high = self.x_ticks[0], self.x_ticks[-1]
        return self.left + (value - low) / (high - low) * (self.right - self.left)

    def y(self, value: float) -> float:
        low, high = self.y_ticks[0], self.y_ticks[-1]
        return self.bottom - (value - low) / (high - low) * (self.bottom - self.top)

    def axes(self, x_name="", y_name="", with_y=True, y_title_x=None) -> None:
        c = self.canvas
        for tick in self.y_ticks:
            y = self.y(tick)
            c.line(self.left, y, self.right, y, GRID)
            if with_y:
                c.text(self.left - 8, y + 4, self.y_text(tick), "end", 11, SOFT)
        c.line(self.left, self.bottom, self.right, self.bottom, RULE)
        for tick in self.x_ticks:
            x = self.x(tick)
            c.line(x, self.bottom, x, self.bottom + 4, RULE)
            c.text(x, self.bottom + 18, self.x_text(tick), "middle", 11, SOFT)
        middle = (self.left + self.right) / 2
        if x_name:
            c.text(middle, self.bottom + 38, x_name, "middle", 12)
        if y_name:
            x = self.left - 56 if y_title_x is None else y_title_x
            c.text(x, (self.top + self.bottom) / 2, y_name, "middle", 12, turn=-90)


def legend(canvas: Canvas, x: float, y: float, entries: Sequence[tuple]) -> None:
    """One row of names, each beside its mark: ``(name, colour, shape, hollow)``."""
    for name, colour, shape, hollow in entries:
        canvas.mark(x + 5, y - 4, colour, shape, 5, hollow)
        canvas.text(x + 15, y, name, size=12)
        x += 15 + width_of(name) + 20
