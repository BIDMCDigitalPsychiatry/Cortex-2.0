"""Time between observations: pairs, classes, gaps, and time shared over windows.

An observation is a point. It establishes no elapsed time by itself, and neither
do two of them: a pair only says that nothing was observed in between. Whether
its time counts as covered is a decision of the sensor, given here as an
:class:`IntervalPolicy`. A policy may leave time undecided for good, as for a
stream of points without a justified cadence; then every duration of support
stays undefined instead of zero.

* :func:`consecutive_pairs` forms the pairs of ordered observations and keeps
  apart what lies on two sides of a boundary (segment, device, file, block).
* :func:`classify` gives each pair a class of the policy.
* :class:`IntervalTally` adds pairs up over any read chunks and gives the timing
  figures of :data:`TIMING_FIELDS`.
* :func:`shared_over_bins`, :func:`longest_in_bins`, :func:`bins_touched` and
  :func:`clip_bounds` divide elapsed time at window edges.

Times are integer UTC milliseconds and observed timestamps are never moved.
Intervals are half-open. Pairs are transient: a long gap is one pair, never one
record per reading that might have been expected.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

SUPPORTED, UNSUPPORTED = "supported", "unsupported"
#: The observations cannot say whether the time was covered.
NOT_IDENTIFIABLE = "not_identifiable"
SUPPORT_STATUSES = (SUPPORTED, UNSUPPORTED, NOT_IDENTIFIABLE)


# Pairs and classes ----------------------------------------------------------------


@dataclass(frozen=True)
class Pairs:
    """Consecutive observations.

    Attributes:
        start_ms, end_ms: Times of the earlier and the later observation.
        key: Boundary key of the later observation.
        same_key: Both observations have that key, so no boundary is between.
    """

    start_ms: np.ndarray
    end_ms: np.ndarray
    key: np.ndarray
    same_key: np.ndarray

    def __len__(self) -> int:
        return len(self.end_ms)

    @property
    def elapsed_ms(self) -> np.ndarray:
        return self.end_ms - self.start_ms

    def within(self) -> Pairs:
        """Only the pairs that cross no boundary."""
        same = self.same_key
        return Pairs(self.start_ms[same], self.end_ms[same], self.key[same], same[same])


def _as_keys(keys) -> np.ndarray:
    """Keys as they are: an array of its own type, anything else as objects."""
    if isinstance(keys, np.ndarray):
        return keys
    out = np.empty(len(keys), dtype=object)
    out[:] = list(keys)
    return out


def consecutive_pairs(
    times: np.ndarray, keys: np.ndarray, *, before: tuple[Any, Any] | None = None
) -> Pairs:
    """Pairs of neighbouring observations, boundaries marked and not removed.

    Args:
        times: Observation times in order.
        keys: What an observation belongs to. Two neighbours with different
            keys have a boundary between them. Keys are opaque: they are only
            compared, never converted, cut or joined into one array.
        before: Time and key of the observation just before the first one, if
            the pair of these two is wanted as well.

    Raises:
        ValueError: The times go backwards, or there is not one key for each.
    """
    times, keys = np.asarray(times), _as_keys(keys)
    if len(times) != len(keys):
        raise ValueError("Every observation needs one key.")
    start, end, later = times[:-1], times[1:], keys[1:]
    same = np.asarray(later == keys[:-1], dtype=bool)
    if before is not None and len(times):
        # The key of the earlier observation is compared as it is. Put into the
        # array it could take on another type or be cut to the array's width.
        start = np.concatenate([np.asarray([before[0]], dtype=times.dtype), start])
        end, later = times, keys
        same = np.concatenate([[bool(keys[0] == before[1])], same])
    if np.any(end < start):
        raise ValueError("Observations must be in time order to form pairs.")
    return Pairs(start, end, later, same)


@dataclass(frozen=True)
class IntervalClass:
    """One class of a policy.

    Attributes:
        name: Word in the reports.
        status: One of :data:`SUPPORT_STATUSES`.
        reason: Why the time is not supported, or None.
        ends_bout: The recording is interrupted here.
        in_cadence: The pair takes part in the estimate of the cadence.
    """

    name: str
    status: str
    reason: str | None = None
    ends_bout: bool = False
    in_cadence: bool = True


@dataclass(frozen=True)
class IntervalPolicy:
    """What a sensor decides about the time between two observations.

    Attributes:
        version: Version of the rule.
        classes: The classes.
        assign: Pairs -> place of each pair's class in ``classes``.
        expected_period_ms: Time between readings that a protocol or a
            documented device setting justifies, else None. Never a figure
            estimated from the same observations.
    """

    version: str
    classes: tuple[IntervalClass, ...]
    assign: Callable[[Pairs], np.ndarray]
    expected_period_ms: float | None = None

    @property
    def credits_time(self) -> bool:
        """Whether any class can support elapsed time."""
        return any(c.status == SUPPORTED for c in self.classes)


def point_policy(max_gap_ms: int, version: str) -> IntervalPolicy:
    """Points without a justified cadence: no pair establishes covered time.

    Up to ``max_gap_ms`` the time between is not identifiable; a longer one, or
    a boundary, interrupts the recording.
    """
    return IntervalPolicy(
        version,
        (
            IntervalClass("within_limit", NOT_IDENTIFIABLE, "point_observations"),
            IntervalClass("recording_gap", UNSUPPORTED, "gap_above_limit", True, False),
            IntervalClass("boundary", UNSUPPORTED, "boundary_between", True, False),
        ),
        lambda p: np.select([p.elapsed_ms > max_gap_ms, ~p.same_key], [1, 2], 0),
    )


@dataclass(frozen=True)
class Intervals:
    """Pairs with the class a policy gave them."""

    pairs: Pairs
    code: np.ndarray
    policy: IntervalPolicy

    def flags(self, attribute: str) -> np.ndarray:
        """An attribute of each pair's class."""
        return np.array([getattr(c, attribute) for c in self.policy.classes])[self.code]

    def records(self, owner: Mapping[str, Any], *, merge: bool = True) -> pd.DataFrame:
        """The interval records, for bounded use in memory.

        Args:
            owner: Ownership and source keys, repeated in every row.
            merge: Join neighbours of one class and key into one record.

        Returns:
            ``owner``, ``start_ms``, ``end_ms``, ``elapsed_ms``, ``n_pairs``,
            ``expected_period_ms``, ``interval_class``, ``support_status``,
            ``reason`` and ``rule_version``.
        """
        p, n = self.pairs, len(self.pairs)
        new = np.ones(n, dtype=bool)
        if merge and n:
            new[1:] = (self.code[1:] != self.code[:-1]) | (p.key[1:] != p.key[:-1])
            new |= ~p.same_key
        first = np.flatnonzero(new)
        last = np.r_[first[1:], n][: len(first)] - 1
        kinds = [self.policy.classes[c] for c in self.code[first]]
        return pd.DataFrame(
            {
                **{k: [v] * len(first) for k, v in owner.items()},
                "start_ms": p.start_ms[first],
                "end_ms": p.end_ms[last],
                "elapsed_ms": p.end_ms[last] - p.start_ms[first],
                "n_pairs": last - first + 1,
                "expected_period_ms": pd.array(
                    [self.policy.expected_period_ms] * len(first), dtype="Float64"
                ),
                "interval_class": [k.name for k in kinds],
                "support_status": [k.status for k in kinds],
                "reason": [k.reason for k in kinds],
                "rule_version": self.policy.version,
            }
        )


def classify(pairs: Pairs, policy: IntervalPolicy) -> Intervals:
    """Gives every pair the class of a policy."""
    return Intervals(pairs, np.asarray(policy.assign(pairs), dtype=np.int64), policy)


# Timing figures -------------------------------------------------------------------

TIMING_VERSION = "1.0"
#: name -> (dtype, unit, what it is and when it is null). A pair is the time
#: between two neighbouring admitted observations.
TIMING_FIELDS: Mapping[str, tuple[str, str, str]] = {
    "timing_version": ("category", "-", "Version of these definitions."),
    "interval_rule_version": ("category", "-", "Version of the sensor's policy."),
    "n_observations": ("int64", "observations", "Admitted observations."),
    "n_intervals": ("int64", "pairs", "Pairs, gaps and boundaries included."),
    "interval_median_ms": ("float64", "ms", "Median of all pairs. Null: no pair."),
    "interval_iqr_ms": (
        "float64",
        "ms",
        "Interquartile range of all pairs. Null: no pair.",
    ),
    "n_cadence_intervals": (
        "int64",
        "pairs",
        "Pairs without a gap or boundary; the base of the cadence figures.",
    ),
    "cadence_rate_hz": (
        "float64",
        "Hz",
        "1000 / median of the cadence pairs. Null: no such pair.",
    ),
    "bout_rate_hz": (
        "float64",
        "Hz",
        "Pairs that interrupt nothing / their summed time. Null: no such pair.",
    ),
    "expected_period_ms": (
        "float64",
        "ms",
        "Period a protocol justifies. Null: none is justified.",
    ),
    "jitter_ms": (
        "float64",
        "ms",
        (
            "Interquartile range of cadence pair - expected period. Null: no expected "
            "period or no pair. Timing variability, never clock drift."
        ),
    ),
    "rate_deviation": (
        "float64",
        "ratio",
        "(cadence rate - expected rate) / expected rate. Null: as jitter_ms.",
    ),
    "longest_gap_ms": (
        "int64",
        "ms",
        "Longest time without an admitted observation, period edges included.",
    ),
    "longest_gap_at_edge": ("bool", "-", "That time touches the period's edge."),
    "n_bouts": ("int64", "bouts", "Recordings without an interruption."),
    "bout_ms": ("int64", "ms", "Summed time from first to last reading of the bouts."),
    "n_interruptions": ("int64", "pairs", "Pairs that end a bout."),
    "interruption_ms": ("int64", "ms", "Their summed time."),
    "n_supported_intervals": (
        "Int64",
        "pairs",
        "Pairs whose time the policy supports. Null: it supports none by design.",
    ),
    "supported_ms": ("Int64", "ms", "Their summed time. Null: as the count."),
    "not_identifiable_ms": (
        "int64",
        "ms",
        "Time that is neither known to be covered nor known not to be.",
    ),
}
INTERVAL_CLASS_FIELDS: Mapping[str, tuple[str, str, str]] = {
    "interval_class": ("category", "-", "Class of the sensor's policy."),
    "support_status": ("category", "-", "supported, unsupported, not_identifiable."),
    "reason": ("category", "-", "Why the time is not supported. Null: it is."),
    "rule_version": ("category", "-", "Version of the policy."),
    "n_intervals": ("int64", "pairs", "Pairs of the class; a true zero is kept."),
    "elapsed_ms": ("int64", "ms", "Their summed time."),
    "longest_ms": ("Int64", "ms", "The longest one. Null: no pair."),
}


def _quantiles(values: np.ndarray, counts: np.ndarray, q) -> np.ndarray:
    """``np.quantile`` of ``values`` repeated ``counts`` times, values sorted."""
    ends = np.cumsum(counts)
    at = np.asarray(q, dtype=np.float64) * (ends[-1] - 1)
    low = np.floor(at).astype(np.int64)
    a = values[np.searchsorted(ends, low, "right")].astype(np.float64)
    b = values[np.searchsorted(ends, np.ceil(at).astype(np.int64), "right")]
    return a + (b - a) * (at - low)


class IntervalTally:
    """Adds up the intervals of one recording over any number of chunks.

    The result does not depend on how the observations were cut: the last one of
    a chunk is carried to the next. What is kept grows with the number of
    different interval lengths, not with the number of observations.

    Args:
        start_ms, end_ms: The half-open period the recording is judged over.
    """

    def __init__(self, start_ms: int, end_ms: int):
        self.start_ms, self.end_ms = int(start_ms), int(end_ms)
        self.n_observations = 0
        self.policy: IntervalPolicy | None = None
        self._first: int | None = None
        self._last: tuple[Any, Any] | None = None
        self._cut = False
        #: (class, elapsed) -> number of pairs.
        self._counts: dict[tuple[int, int], int] = {}

    def cut(self) -> None:
        """A boundary, as between two blocks: no pair joins the two sides."""
        self._cut = True

    def add(self, times: np.ndarray, keys: np.ndarray, policy: IntervalPolicy) -> None:
        """Takes in the next observations, later than all before.

        Raises:
            ValueError: They are not in time order, or the policy has other
                classes than the one before.
        """
        if self.policy is None:
            self.policy = policy
        elif (self.policy.version, self.policy.classes) != (
            policy.version,
            policy.classes,
        ):
            raise ValueError("One tally needs one interval policy.")
        times, keys = np.asarray(times), _as_keys(keys)
        pairs = consecutive_pairs(times, keys, before=self._last)
        if not len(times):
            return
        if self._cut and self._last is not None:  # The first pair is the one across.
            pairs.same_key[0] = False
        if self._first is None:
            self._first = int(times[0])
        self.n_observations += len(times)
        self._last = (times[-1], keys[-1])
        self._cut = False
        found = classify(pairs, policy)
        for c in np.unique(found.code).tolist():
            ms, n = np.unique(pairs.elapsed_ms[found.code == c], return_counts=True)
            for key, count in zip(ms.tolist(), n.tolist(), strict=True):
                self._counts[c, key] = self._counts.get((c, key), 0) + count

    def _of(self, wanted) -> tuple[np.ndarray, np.ndarray]:
        """Sorted interval lengths of the wanted classes, with their counts."""
        found: dict[int, int] = {}
        for (c, ms), n in self._counts.items():
            if wanted(self.policy.classes[c]):
                found[ms] = found.get(ms, 0) + n
        order = sorted(found)
        return (
            np.array(order, dtype=np.int64),
            np.array([found[k] for k in order], dtype=np.int64),
        )

    def classes(self) -> list[dict[str, Any]]:
        """One row of :data:`INTERVAL_CLASS_FIELDS` per class, zeros included."""
        rows = []
        for kind in () if self.policy is None else self.policy.classes:
            ms, n = self._of(lambda c, kind=kind: c is kind)
            rows.append(
                {
                    "interval_class": kind.name,
                    "support_status": kind.status,
                    "reason": kind.reason,
                    "rule_version": self.policy.version,
                    "n_intervals": int(n.sum()),
                    "elapsed_ms": int((ms * n).sum()),
                    "longest_ms": int(ms[-1]) if len(ms) else None,
                }
            )
        return rows

    def summary(self) -> dict[str, Any]:
        """The fields of :data:`TIMING_FIELDS`."""
        if self.policy is None:
            raise ValueError("Nothing was added, so no interval policy is known.")

        def total(wanted) -> tuple[int, int]:
            ms, n = self._of(wanted)
            return int(n.sum()), int((ms * n).sum())

        every, n_every = self._of(lambda c: True)
        low, middle, high = (
            _quantiles(every, n_every, [0.25, 0.5, 0.75])
            if len(every)
            else (np.nan,) * 3
        )
        steady, n_steady = self._of(lambda c: c.in_cadence)
        q1, median, q3 = (
            _quantiles(steady, n_steady, [0.25, 0.5, 0.75])
            if len(steady)
            else (np.nan,) * 3
        )
        rate = 1000.0 / median if median > 0 else np.nan
        expected = self.policy.expected_period_ms
        n_in, ms_in = total(lambda c: not c.ends_bout)
        n_out, ms_out = total(lambda c: c.ends_bout)
        n_supported, supported = total(lambda c: c.status == SUPPORTED)
        credits = self.policy.credits_time
        if self._first is None:
            edges = [self.end_ms - self.start_ms]
        else:
            edges = [self._first - self.start_ms, self.end_ms - int(self._last[0])]
        inner = int(every[-1]) if len(every) else 0
        return {
            "timing_version": TIMING_VERSION,
            "interval_rule_version": self.policy.version,
            "n_observations": self.n_observations,
            "n_intervals": int(n_every.sum()),
            "interval_median_ms": float(middle),
            "interval_iqr_ms": float(high - low),
            "n_cadence_intervals": int(n_steady.sum()),
            "cadence_rate_hz": float(rate),
            "bout_rate_hz": 1000.0 * n_in / ms_in if ms_in else np.nan,
            "expected_period_ms": np.nan if expected is None else float(expected),
            "jitter_ms": np.nan if expected is None else float(q3 - q1),
            "rate_deviation": np.nan
            if expected is None
            else float(rate * expected / 1000.0 - 1.0),
            "longest_gap_ms": max(inner, *edges),
            "longest_gap_at_edge": max(edges) >= inner,
            "n_bouts": n_out + 1 if self.n_observations else 0,
            "bout_ms": ms_in,
            "n_interruptions": n_out,
            "interruption_ms": ms_out,
            "n_supported_intervals": n_supported if credits else None,
            "supported_ms": supported if credits else None,
            "not_identifiable_ms": total(lambda c: c.status == NOT_IDENTIFIABLE)[1],
        }


# Elapsed time and windows ---------------------------------------------------------


def clip_bounds(start, end, low: int, high: int) -> tuple[np.ndarray, np.ndarray]:
    """Window bounds cut to ``[low, high)``. A window outside becomes empty."""
    return np.clip(start, low, high), np.clip(end, low, high)


def overlap_ms(start, end, low: int | None, high: int | None) -> np.ndarray:
    """Time of each ``[start, end)`` inside bounds that may be open, never below 0."""
    first = start if low is None else np.maximum(start, low)
    last = end if high is None else np.minimum(end, high)
    return np.maximum(last - first, 0)


def shared_over_bins(
    lo: np.ndarray, hi: np.ndarray, weight: np.ndarray, edges: np.ndarray
) -> np.ndarray:
    """Sum of ``weight * |[lo, hi) ∩ [edges[k], edges[k + 1])|`` for each k.

    The intervals are sorted and disjoint. An interval that crosses an edge is
    divided there, so every millisecond counts once. Evaluates the cumulative,
    piecewise linear sum at the edges: O((K + I) log I), exact for integers.
    """
    if lo.size == 0:
        return np.zeros(edges.size - 1, dtype=weight.dtype)
    cum = np.r_[0, np.cumsum(weight * (hi - lo))]
    j = np.searchsorted(lo, edges, "right") - 1
    jj = np.maximum(j, 0)
    at = cum[jj] + weight[jj] * (np.minimum(edges, hi[jj]) - lo[jj])
    return np.diff(np.where(j >= 0, at, 0))


def longest_in_bins(
    longest: np.ndarray, a: np.ndarray, b: np.ndarray, bins: np.ndarray
) -> None:
    """``longest[d] = max(longest[d], |[a, b) ∩ bin d|)`` for sorted disjoint spans."""
    keep = b > a
    a, b = a[keep], b[keep]
    if not a.size:
        return
    da = np.searchsorted(bins, a, "right") - 1
    n = np.searchsorted(bins, b - 1, "right") - da
    d = np.repeat(da, n) + np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    length = np.minimum(np.repeat(b, n), bins[d + 1]) - np.maximum(
        np.repeat(a, n), bins[d]
    )
    first = np.flatnonzero(np.r_[True, d[1:] != d[:-1]])
    days = d[first]
    longest[days] = np.maximum(longest[days], np.maximum.reduceat(length, first))


def bins_touched(
    first_ms: np.ndarray, last_ms: np.ndarray, first_bin: int, n_bins: int, bin_ms: int
) -> np.ndarray:
    """Bins that hold any instant from a span's first to its last observation.

    Args:
        first_ms, last_ms: Both ends of each span, both observed.
        first_bin: Number of the first bin: its start divided by ``bin_ms``.
        n_bins, bin_ms: Number and width of the bins.
    """
    left = first_ms // bin_ms - first_bin
    right = last_ms // bin_ms - first_bin + 1
    lo, hi = np.clip(left, 0, n_bins), np.clip(right, 0, n_bins)
    keep = hi > lo
    change = np.zeros(n_bins + 1, dtype=np.int64)
    np.add.at(change, lo[keep], 1)
    np.add.at(change, hi[keep], -1)
    return np.cumsum(change[:-1]) > 0


def count_overlapping(first_ms: np.ndarray, last_ms: np.ndarray) -> int:
    """Unordered pairs of spans that share an instant, equal ends included.

    Counted from sorted bounds. The pairs are never listed, so memory grows with
    the number of spans and time with sorting them.
    """
    n = len(first_ms)
    # A pair is apart when one of the two ends before the other begins.
    apart = np.searchsorted(np.sort(last_ms), first_ms, "left").sum()
    return n * (n - 1) // 2 - int(apart)
