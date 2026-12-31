"""Optional screen context of light readings.

Each valid reading is counted by the screen state at its own time. A state is
known only between two events of the episode, and only if it is not too long to
be believed; anything else is unknown, never "off". Events before the episode are
not read, so the first state of an episode is unknown.

The counts are of readings. They do not say for how long it was light or dark
while the screen was on. Nothing here changes a light result, and a failure of the
screen stream never fails the light results.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cortex2_engine.quality.ambient_light_config import ContextSettings
from cortex2_engine.quality.ambient_light_preprocessing import Readings
from cortex2_engine.quality.ambient_light_segments import SegmentSums, overlaps
from cortex2_engine.quality.screen_state import (
    OFF,
    ON,
    STATE_NAMES,
    screen_intervals,
    state_at,
)
from cortex2_engine.windows.pooling import ratio

AVAILABLE = "available"
COUNTS = [f"n_valid_screen_{name}" for name in ("on", "off", "unknown")]


def known_states(events: pd.DataFrame, settings: ContextSettings) -> pd.DataFrame:
    """Known screen states between the events of one episode."""
    return screen_intervals(
        events,
        max_on_ms=round(settings.max_screen_on_s * 1000),
        max_off_ms=round(settings.max_screen_off_s * 1000),
        first_event_is_change=False,
    )


class ScreenCounts:
    """Counts one device's readings by screen state and segment."""

    def __init__(self, edges, states: pd.DataFrame):
        self.edges = np.asarray(edges, dtype="int64")
        self.states = states
        self.n = {
            code: np.zeros(len(self.edges) - 1, dtype="int64") for code in STATE_NAMES
        }

    def add(self, readings: Readings) -> None:
        if not len(readings):
            return
        where = np.searchsorted(self.edges, readings.times, side="right") - 1
        state = state_at(readings.times, self.states)
        for code, total in self.n.items():
            total += np.bincount(where[state == code], minlength=len(total))

    def table(self) -> pd.DataFrame:
        """Returns readings by state, and the time of known states, by segment."""
        size = len(self.edges) - 1
        out = {"start_ms": self.edges[:-1], "end_ms": self.edges[1:]}
        out |= {f"n_valid_screen_{STATE_NAMES[c]}": n for c, n in self.n.items()}
        for code in (ON, OFF):
            part = self.states[self.states["state"] == code]
            where, _, start, end = overlaps(
                self.edges[:-1], self.edges[1:], part["start_ms"], part["end_ms"]
            )
            out[f"screen_{STATE_NAMES[code]}_ms"] = np.bincount(
                where, end - start, minlength=size
            ).astype("int64")
        return pd.DataFrame(out)


def summarize_context(
    quality: pd.DataFrame, context: pd.DataFrame | None, state: str
) -> pd.DataFrame:
    """
    Describes one device's readings by screen state, for each window.

    Parameters
    ----------
    context
        The device's table of ScreenCounts, None if the stream is not available.
    state
        What is known about the screen stream of the episode.

    Raises
    ------
    RuntimeError
        If the readings by state do not add up to the valid readings.
    """
    n = len(quality)
    out = quality[["resolution", "window_id", "start_ms", "end_ms", "n_valid"]].copy()
    out["screen_state"] = state
    names = [*COUNTS, "screen_on_ms", "screen_off_ms"]
    if state != AVAILABLE or context is None:
        for name in names:
            out[name] = pd.array([pd.NA] * n, dtype="Int64")
        out["screen_on_fraction"] = out["screen_known_fraction"] = np.nan
        return out
    sums = SegmentSums(context)
    unknown = quality["n_valid"].isna()
    found = {c: sums.between(c, out["start_ms"], out["end_ms"]) for c in names}
    on, off, rest = (found[c] for c in COUNTS)
    total = on + off + rest
    if (total != quality["n_valid"].fillna(0).to_numpy(dtype="int64"))[~unknown].any():
        raise RuntimeError("Readings by screen state do not add up.")
    for name in names:
        out[name] = pd.Series(found[name]).astype("Int64").mask(unknown)
    out["screen_on_fraction"] = pd.Series(ratio(on, on + off)).mask(unknown)
    out["screen_known_fraction"] = pd.Series(ratio(on + off, total)).mask(unknown)
    return out
