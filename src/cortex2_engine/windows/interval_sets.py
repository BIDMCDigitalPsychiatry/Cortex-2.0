"""Sets of half-open intervals, and which of them several recordings share.

An interval set is an ``(n, 2)`` array of whole numbers: sorted, disjoint, with
no empty row and no two rows that touch. It stands for time in UTC milliseconds
or, just as well, for runs of bin numbers. Every operation is a sorted sweep: no
grid is laid out and no pair of intervals is tried that does not meet.

* :func:`interval_set` makes one from any list of intervals; overlapping, nested,
  repeated and touching ones become one, so nothing is counted twice.
* :func:`intersect`, :func:`unite`, :func:`subtract` and :func:`length`.
* :func:`shared` says for several recordings what all of them have, and what they
  may have where one of them is unknown.
* :class:`SupportRuns` keeps the supported time of a stream of observations as an
  interval set, over any read chunks.
* :class:`BinRule` numbers bins and says which belong to a requested time.

What is unknown is never treated as empty: callers pass the time of which nothing
is known beside what is known.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from cortex2_engine.windows.intervals import (
    SUPPORTED,
    IntervalPolicy,
    classify,
    consecutive_pairs,
)

INTERVAL_SET_VERSION = "1.1"
EMPTY = np.empty((0, 2), dtype=np.int64)
EMPTY.flags.writeable = False


# Sets -----------------------------------------------------------------------------


def interval_set(start, end=None) -> np.ndarray:
    """The set that a list of intervals covers.

    Args:
        start: Starts, or rows of start and end when ``end`` is left out.
        end: Ends. An interval that ends where it starts covers nothing.

    Raises:
        ValueError: A bound is no whole number, or an interval is reversed.
    """
    if end is None:
        rows = np.asarray(start)
        if rows.size == 0:
            return EMPTY
        start, end = rows[:, 0], rows[:, 1]
    lo, hi = np.asarray(start), np.asarray(end)
    if lo.size == 0:
        return EMPTY
    if lo.dtype.kind not in "iu" or hi.dtype.kind not in "iu":
        raise ValueError("Interval bounds must be whole numbers.")
    lo, hi = lo.astype(np.int64), hi.astype(np.int64)
    if np.any(hi < lo):
        raise ValueError("An interval ends before it starts.")
    keep = hi > lo
    lo, hi = lo[keep], hi[keep]
    if not lo.size:
        return EMPTY
    order = np.argsort(lo, kind="stable")
    lo, reach = lo[order], np.maximum.accumulate(hi[order])
    first = np.flatnonzero(np.r_[True, lo[1:] > reach[:-1]])
    last = np.r_[first[1:], len(lo)] - 1
    return np.column_stack([lo[first], reach[last]])


def length(a: np.ndarray) -> int:
    """What a set covers in all."""
    return int((a[:, 1] - a[:, 0]).sum())


def unite(sets: Iterable[np.ndarray]) -> np.ndarray:
    """What at least one of the sets covers."""
    sets = [s for s in sets if len(s)]
    return interval_set(np.concatenate(sets)) if sets else EMPTY


def intersect(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """What both sets cover. Two sets that only touch share nothing."""
    if not len(a) or not len(b):
        return EMPTY
    # Rows of b that end after a row of a starts and start before it ends.
    first = np.searchsorted(b[:, 1], a[:, 0], "right")
    last = np.searchsorted(b[:, 0], a[:, 1], "left")
    n = np.maximum(last - first, 0)
    left = np.repeat(np.arange(len(a)), n)
    right = np.arange(n.sum()) + np.repeat(first - (np.cumsum(n) - n), n)
    return np.column_stack(
        [np.maximum(a[left, 0], b[right, 0]), np.minimum(a[left, 1], b[right, 1])]
    ).astype(np.int64)


def subtract(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """What ``a`` covers and ``b`` does not."""
    if not len(a) or not len(b):
        return a
    low, high = min(a[0, 0], b[0, 0]), max(a[-1, 1], b[-1, 1])
    rest = np.column_stack([np.r_[low, b[:, 1]], np.r_[b[:, 0], high]])
    return intersect(a, interval_set(rest))


def intersect_all(sets: Sequence[np.ndarray]) -> np.ndarray:
    """What every one of the sets covers."""
    out = sets[0]
    for one in sets[1:]:
        out = intersect(out, one)
    return out


def contains(a: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Which points lie in the set. A start does, an end does not."""
    points = np.asarray(points)
    if not len(a):
        return np.zeros(len(points), dtype=bool)
    place = np.searchsorted(a[:, 0], points, "right") - 1
    return (place >= 0) & (points < a[np.maximum(place, 0), 1])


def length_within(a: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """What the set covers of each ``[low, high)``; these may overlap."""
    low, high = np.asarray(low, dtype=np.int64), np.asarray(high, dtype=np.int64)
    if not len(a):
        return np.zeros(len(low), dtype=np.int64)
    before = np.r_[0, np.cumsum(a[:, 1] - a[:, 0])]

    def until(x: np.ndarray) -> np.ndarray:
        place = np.searchsorted(a[:, 0], x, "right") - 1
        at = np.maximum(place, 0)
        inside = np.minimum(x, a[at, 1]) - a[at, 0]
        return np.where(place >= 0, before[at] + inside, 0)

    return until(high) - until(low)


# Several recordings ---------------------------------------------------------------


@dataclass(frozen=True)
class Known:
    """What one recording has, and where nothing is known about it.

    Attributes:
        has: What it is known to have.
        unknown: Where it may have more. The rest is known to be without.
    """

    has: np.ndarray
    unknown: np.ndarray = field(default_factory=lambda: EMPTY)


@dataclass(frozen=True)
class Shared:
    """What several recordings have at once, of ``requested``.

    ``unknown`` may be shared: no recording is known to be without, and at least
    one is not known. ``requested - shared - unknown`` is known not to be shared,
    since one recording that lacks it is enough.
    """

    requested: int
    shared: int
    unknown: int

    @property
    def not_shared(self) -> int:
        return self.requested - self.shared - self.unknown


def shared(within: np.ndarray, recordings: Sequence[Known]) -> Shared:
    """What all recordings have at once inside ``within``."""
    has = intersect_all([within, *(r.has for r in recordings)])
    may = intersect_all([within, *(unite([r.has, r.unknown]) for r in recordings)])
    both = length(has)
    return Shared(length(within), both, length(may) - both)


# Supported time of a stream -------------------------------------------------------


class SupportRuns:
    """Supported time between observations, joined into runs as they arrive.

    It takes what ``intervals.IntervalTally`` takes and follows the same policy and
    the same boundaries. What is kept grows with the interruptions, not with the
    observations, and holds no observation but the last.
    """

    def __init__(self):
        self._runs: list[np.ndarray] = []
        self._last: tuple[Any, Any] | None = None
        # The last observation, as long as no supported pair has reached it.
        self._waiting = np.empty(0, dtype=np.int64)
        self._cut = False
        self.n_observations = 0

    def cut(self) -> None:
        """A boundary: no pair joins the two sides."""
        self._cut = True

    def restart(self) -> None:
        """The next observation has no earlier one, whatever the policy says."""
        self._last, self._cut = None, False

    def add(
        self, times: np.ndarray, keys: np.ndarray, policy: IntervalPolicy
    ) -> np.ndarray:
        """Takes in the next observations, later than all before.

        Returns:
            Times of the observations now known to be in no supported pair.
        """
        pairs = consecutive_pairs(times, keys, before=self._last)
        if not len(times):
            return np.empty(0, dtype=np.int64)
        if self._cut and self._last is not None:
            pairs.same_key[0] = False
        self._last, self._cut = (times[-1], keys[-1]), False
        self.n_observations += len(times)
        good = classify(pairs, policy).flags("status") == SUPPORTED
        found = interval_set(pairs.start_ms[good], pairs.end_ms[good])
        if len(found):
            self._runs.append(found)
        to_earlier = np.zeros(len(times), dtype=bool)
        to_earlier[len(times) - len(good) :] = good
        to_later = np.append(to_earlier[1:], False)
        alone = np.asarray(times, dtype=np.int64)[~(to_earlier | to_later)]
        if not to_earlier[0]:
            alone = np.concatenate([self._waiting, alone])
        n_waiting = int(not to_earlier[-1])  # The next one may still support it.
        self._waiting = alone[len(alone) - n_waiting :]
        return alone[: len(alone) - n_waiting]

    def finish(self) -> np.ndarray:
        """No more will come: the last observation, if no supported pair has it."""
        alone, self._waiting = self._waiting, self._waiting[:0]
        return alone

    def runs(self) -> np.ndarray:
        """The supported time as an interval set."""
        self._runs = [unite(self._runs)]
        return self._runs[0]


# Bins -----------------------------------------------------------------------------


@dataclass(frozen=True)
class BinRule:
    """Bins of one width, numbered from an origin.

    Attributes:
        width: Width of a bin.
        origin: Where bin 0 starts.
        whole_only: Only bins that lie wholly in the requested time belong to it.
            Otherwise a bin that is cut belongs to it with the part inside.
    """

    width: int
    origin: int
    whole_only: bool = True

    def __post_init__(self):
        if self.width <= 0:
            raise ValueError("A bin needs a width above zero.")

    def number(self, times: np.ndarray) -> np.ndarray:
        return (np.asarray(times, dtype=np.int64) - self.origin) // self.width

    def touched(self, time: np.ndarray) -> np.ndarray:
        """Runs of the bins that hold any of this time."""
        if not len(time):
            return EMPTY
        return interval_set(self.number(time[:, 0]), self.number(time[:, 1] - 1) + 1)

    def requested(self, time: np.ndarray) -> np.ndarray:
        """Runs of the bins that belong to a requested time."""
        if not self.whole_only or not len(time):
            return self.touched(time)
        first, last = self.number(time[:, 0] + self.width - 1), self.number(time[:, 1])
        return interval_set(first, np.maximum(first, last))


def runs_of_numbers(numbers: np.ndarray) -> np.ndarray:
    """An interval set from single whole numbers, such as occupied bins."""
    numbers = np.asarray(numbers, dtype=np.int64)
    return interval_set(numbers, numbers + 1)
