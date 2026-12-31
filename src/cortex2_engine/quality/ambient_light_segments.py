"""Adds up readings by short segment of time.

A segment is a fixed step of UTC time, 15 minutes by default, cut wherever a
later window needs an edge. Every column is a count or a sum of whole numbers
over the readings that lie in the segment, so any window made of whole segments
is exact, whatever the chunks were. No column gives a reading a duration.

Kept besides the sums: when each bout and each run of zero lux began and
ended, how often each sampling interval occurred, and counts that describe
how values repeat. Single readings are not kept.

What an interval between two readings means is decided by the shared point
policy (``windows/intervals.py``): up to the bout gap, that exact length
included, nothing is known about the time between; a longer one interrupts the
recording.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cortex2_engine.quality.ambient_light_preprocessing import (
    COLOR_INVALID,
    COLOR_MALFORMED,
    COLOR_MISSING,
    COLOR_VALID,
    Readings,
    Rejected,
)
from cortex2_engine.windows.intervals import (
    IntervalPolicy,
    IntervalTally,
    Pairs,
    classify,
    point_policy,
)
from cortex2_engine.windows.pooling import pooled

INTERVAL_RULE_VERSION = "light-points-1.0"
SUMS = [
    "n_valid",
    "zero_n",
    "color_valid_n",
    "color_missing_n",
    "color_malformed_n",
    "color_invalid_n",
    "interval_n",
    "interval_ms",
    "interval_ms2",
    "adjacent_n",
    "repeat_n",
    "repeat_nonzero_n",
    "boundary_n",
    "n_invalid",
    "n_repeats",
    "n_conflicts",
    "n_times_conflict",
    "n_times_invalid",
]
NO_TIME = -1
#: Bytes per distinct positive lux value while values are counted.
BYTES_PER_VALUE = 64
#: Bytes per bout or run of zeros in the tables of an episode.
BYTES_PER_RUN = 96


class WindowEdgeError(ValueError):
    """A window needs an edge that the saved segments do not have."""


def class_column(index: int) -> str:
    """Name of the column that counts one sampling interval class."""
    return f"interval_class_{index:02d}_n"


def segment_edges(
    start_ms: int, end_ms: int, segment_minutes: int, cuts=()
) -> np.ndarray:
    """Returns the segment edges of one episode, both ends included."""
    step = segment_minutes * 60_000
    grid = np.arange(start_ms // step + 1, -(-end_ms // step)) * step
    edges = np.unique(
        np.concatenate([[start_ms, end_ms], grid, np.asarray(list(cuts))])
    ).astype("int64")
    return edges[(edges >= start_ms) & (edges <= end_ms)]


def light_policy(bout_gap_ms: int) -> IntervalPolicy:
    """The shared policy for points without a justified cadence."""
    return point_policy(int(bout_gap_ms), INTERVAL_RULE_VERSION)


class _Runs:
    """First and last reading of runs, and their number, across batches."""

    def __init__(self):
        self.parts = {name: [] for name in ("start", "end", "first", "last")}
        self.n = 0

    def add(self, starts, ends, times, order) -> None:
        for name, values in (
            ("start", times[starts]),
            ("end", times[ends]),
            ("first", order[starts]),
            ("last", order[ends]),
        ):
            if len(values):
                self.parts[name].append(values)
        self.n += int(ends.sum())

    def table(self) -> pd.DataFrame:
        def join(name):
            parts = self.parts[name]
            return (np.concatenate(parts) if parts else np.zeros(0)).astype("int64")

        return pd.DataFrame(
            {
                "start_ms": join("start"),
                "end_ms": join("end"),
                "samples": join("last") - join("first") + 1,
            }
        )


class SegmentAccumulator:
    """
    Collects everything that is kept about one device's readings.

    Parameters
    ----------
    edges
        Output of segment_edges.
    bout_gap_ms
        A longer interval ends a recording bout.
    interval_edges_s
        Lower edges of the sampling interval classes.
    boundary_lux
        Values at which readings are counted.
    """

    def __init__(self, edges, *, bout_gap_ms, interval_edges_s, boundary_lux):
        self.edges = np.asarray(edges, dtype="int64")
        self.gap = int(bout_gap_ms)
        self.policy = light_policy(self.gap)
        self.interval_edges_ms = np.asarray(interval_edges_s) * 1000.0
        self.boundary_lux = np.asarray(boundary_lux, dtype="float64")
        size = len(self.edges) - 1
        names = SUMS + [class_column(i) for i in range(len(self.interval_edges_ms))]
        self.sums = {name: np.zeros(size, dtype="int64") for name in names}
        self.first_ms = np.full(size, NO_TIME, dtype="int64")
        self.last_ms = np.full(size, NO_TIME, dtype="int64")
        self.longest_repeat = np.zeros(size, dtype="int64")
        self.interval_counts = np.zeros(self.gap + 1, dtype="int64")
        self.bouts, self.zeros = _Runs(), _Runs()
        self.tally = IntervalTally(int(self.edges[0]), int(self.edges[-1]))
        self.tally.add(np.zeros(0, "int64"), np.zeros(0, "int8"), self.policy)
        self._order = 0
        self._open_run = np.zeros((0, 2), dtype="int64")
        self._run_lengths: dict[int, int] = {}
        self._values: list[pd.Series] = []

    @property
    def kept_bytes(self) -> int:
        """Memory of what grows with the recording and not with its segments."""
        return (
            sum(map(len, self._values)) * BYTES_PER_VALUE
            + (self.bouts.n + self.zeros.n) * BYTES_PER_RUN
        )

    def _where(self, times) -> np.ndarray:
        return np.searchsorted(self.edges, times, side="right") - 1

    def _add(self, name, where, weights=None) -> None:
        self.sums[name] += np.bincount(
            where, weights, minlength=len(self.edges) - 1
        ).astype("int64")

    def add(self, readings: Readings, rejected: Rejected) -> None:
        for name, times in (
            ("n_invalid", rejected.invalid_ms),
            ("n_repeats", rejected.repeat_ms),
            ("n_conflicts", rejected.conflict_ms),
            ("n_times_conflict", rejected.conflict_time_ms),
            ("n_times_invalid", rejected.invalid_time_ms),
        ):
            if len(times):
                self._add(name, self._where(times))
        if len(readings):
            self.tally.add(readings.times, np.zeros(len(readings), "int8"), self.policy)
            self._add_readings(readings)
            self._add_intervals(readings)
            self._add_runs(readings)
            self._add_values(readings)

    def _add_readings(self, r: Readings) -> None:
        where = self._where(r.times)
        self._add("n_valid", where)
        self._add("zero_n", where[r.lux == 0])
        for name, code in (
            ("color_valid_n", COLOR_VALID),
            ("color_missing_n", COLOR_MISSING),
            ("color_malformed_n", COLOR_MALFORMED),
            ("color_invalid_n", COLOR_INVALID),
        ):
            self._add(name, where[r.color == code])
        # Readings arrive in time order, so the first of a segment stays first.
        segment, first = np.unique(where, return_index=True)
        last = np.append(first[1:], len(where)) - 1
        new = self.first_ms[segment] == NO_TIME
        self.first_ms[segment[new]] = r.times[first[new]]
        self.last_ms[segment] = r.times[last]

    def _interrupts(self, start_ms, end_ms) -> np.ndarray:
        """Whether the policy ends a bout between two neighbors, by pair."""
        same = np.ones(len(start_ms), dtype=bool)
        pairs = Pairs(start_ms, end_ms, np.zeros(len(start_ms), "int8"), same)
        return classify(pairs, self.policy).flags("ends_bout")

    def _add_intervals(self, r: Readings) -> None:
        """An interval belongs to the segment of its first reading."""
        followed = r.next_ms >= 0
        start, end = r.times[followed], r.next_ms[followed]
        step, where = end - start, self._where(start)
        place = np.searchsorted(self.interval_edges_ms, step, "right") - 1
        for index in np.unique(place):
            self._add(class_column(index), where[place == index])
        inside = ~self._interrupts(start, end)
        step, where = step[inside], where[inside]
        self._add("interval_n", where)
        self._add("interval_ms", where, step)
        self._add("interval_ms2", where, step**2)
        self.interval_counts += np.bincount(step, minlength=self.gap + 1)

    def _add_runs(self, r: Readings) -> None:
        order = self._order + np.arange(len(r))
        opens, closes = r.prev_ms < 0, r.next_ms < 0
        opens[~opens] = self._interrupts(r.prev_ms[~opens], r.times[~opens])
        closes[~closes] = self._interrupts(r.times[~closes], r.next_ms[~closes])
        self.bouts.add(opens, closes, r.times, order)
        zero = r.lux == 0
        self.zeros.add(
            zero & (opens | (r.prev_lux != 0)),
            zero & (closes | (r.next_lux != 0)),
            r.times,
            order,
        )

        # A repeat has the same lux as the reading before it in its bout.
        where = self._where(r.times)
        repeats = ~opens & (r.lux == r.prev_lux)
        goes_on = ~closes & (r.lux == r.next_lux)
        self._add("adjacent_n", where[~opens])
        self._add("repeat_n", where[repeats])
        self._add("repeat_nonzero_n", where[repeats & ~zero])
        starts = ~zero & goes_on & ~repeats
        ends = ~zero & repeats & ~goes_on
        run = np.concatenate([self._open_run, np.column_stack([where, order])[starts]])
        n_closed = int(ends.sum())
        length = order[ends] - run[:n_closed, 1] + 1
        np.maximum.at(self.longest_repeat, run[:n_closed, 0], length)
        for value, count in zip(*np.unique(length, return_counts=True), strict=True):
            self._run_lengths[int(value)] = self._run_lengths.get(int(value), 0) + int(
                count
            )
        self._open_run = run[n_closed:]
        self._order += len(r)

    def _add_values(self, r: Readings) -> None:
        if len(self.boundary_lux):
            at = np.isin(r.lux, self.boundary_lux)
            self._add("boundary_n", self._where(r.times[at]))
        value, count = np.unique(r.lux[r.lux > 0], return_counts=True)
        self._values.append(pd.Series(count, index=value))
        if len(self._values) >= 64:
            self._values = [self._value_counts()]

    def _value_counts(self) -> pd.Series:
        if not self._values:
            return pd.Series(dtype="int64")
        return pd.concat(self._values).groupby(level=0).sum()

    def tables(self) -> dict[str, pd.DataFrame]:
        """
        Returns what is saved about the device.

        The value table says how concentrated the values are. It holds
        counts only, never a light level.
        """
        segments = pd.DataFrame(
            {"start_ms": self.edges[:-1], "end_ms": self.edges[1:]}
            | self.sums
            | {
                "first_ms": self.first_ms,
                "last_ms": self.last_ms,
                "repeat_run_longest_n": self.longest_repeat,
            }
        )
        step = np.flatnonzero(self.interval_counts)
        values = self._value_counts()
        highest = float(values.index.max()) if len(values) else np.nan
        concentration = pd.DataFrame(
            {
                "positive_n": [int(values.sum())],
                "distinct_positive_n": [len(values)],
                "most_common_positive_n": [int(values.max()) if len(values) else 0],
                "at_own_maximum_n": [int(values.iloc[-1]) if len(values) else 0],
                "own_maximum_is_boundary": [bool(np.isin(highest, self.boundary_lux))],
            }
        )
        boundary = pd.DataFrame(
            {
                "boundary_lux": self.boundary_lux,
                "n": np.array(
                    [int(values.get(v, 0)) for v in self.boundary_lux], dtype="int64"
                ),
            }
        )
        lengths = sorted(self._run_lengths.items())
        return {
            "segments": segments,
            "bouts": self.bouts.table(),
            "zero_runs": self.zeros.table(),
            "intervals": pd.DataFrame(
                {"interval_ms": step, "n": self.interval_counts[step]}
            ),
            "repeat_runs": pd.DataFrame(
                lengths, columns=["samples", "n"], dtype="int64"
            ),
            "concentration": concentration,
            "boundaries": boundary,
        }


class SegmentSums:
    """Adds saved segments up over any windows, exactly."""

    def __init__(self, segments: pd.DataFrame):
        self.edges = np.append(
            segments["start_ms"].to_numpy(), segments["end_ms"].iloc[-1]
        )
        self.table = segments

    def place(self, times) -> np.ndarray:
        """Returns the segment edge at each time."""
        times = np.asarray(times, dtype="int64")
        place = np.searchsorted(self.edges, times)
        known = self.edges[np.minimum(place, len(self.edges) - 1)] == times
        if not known.all():
            raise WindowEdgeError(
                "A window edge does not fall on a saved segment edge. The "
                "raw data must be read again with that edge."
            )
        return place

    def between(self, name: str, starts, ends) -> np.ndarray:
        """Returns the sum of one column over each window."""
        a, b = self.place(starts), self.place(ends)
        return pooled(self.table[name].to_numpy(), a, b).astype("int64")


def overlaps(
    window_start, window_end, bin_start, bin_end
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Lists every overlap between windows and sorted, separate bins.

    Windows may overlap each other. Bins may not.

    Returns
    -------
    tuple
        Window index, bin index, and the start and end of each overlap.
    """
    window_start, window_end, bin_start, bin_end = (
        np.asarray(values, dtype="int64")
        for values in (window_start, window_end, bin_start, bin_end)
    )
    first = np.searchsorted(bin_end, window_start, side="right")
    last = np.searchsorted(bin_start, window_end, side="left")
    count = np.maximum(last - first, 0)
    window = np.repeat(np.arange(len(window_start)), count)
    opening = np.cumsum(count) - count
    index = first[window] + np.arange(len(window)) - opening[window]
    start = np.maximum(window_start[window], bin_start[index])
    end = np.minimum(window_end[window], bin_end[index])
    # A bin of no length, such as a one-reading bout, overlaps nothing.
    real = end > start
    return window[real], index[real], start[real], end[real]
