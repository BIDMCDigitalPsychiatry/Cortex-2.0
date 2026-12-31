"""Sums and means of fixed-width bins inside windows.

A window takes the bins that lie wholly inside it. A bin that it cuts is counted
as straddling and gives nothing: no bin is prorated. Counts are summed before
any division, so a ratio of a window is one ratio and not a mean of ratios. The
width of the bins is always the caller's.

Windows may overlap in any way. No function lists the bins of the windows, so the
working memory grows with the number of bins plus the number of windows and never
with their product (:func:`scratch_bytes`).
"""

from __future__ import annotations

import numpy as np

#: Windows whose measured values are summed in one call. It changes no result.
WINDOWS_AT_ONCE = 1 << 14


def scratch_bytes(n_bins: int, n_windows: int) -> int:
    """Most working memory of one call here, its results included.

    Four arrays of eight bytes over the bins, six over the windows, and the row
    ranges and sums of one batch of windows.
    """
    batch = min(int(n_windows), WINDOWS_AT_ONCE)
    return 32 * (int(n_bins) + 1) + 48 * int(n_windows) + 64 * batch + 4096


def whole_bins(
    slots: np.ndarray, start, end, bin_ms: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Row ranges of the whole bins inside each window.

    Args:
        slots: Sorted bin starts that have a row, multiples of ``bin_ms``.
        start, end: Clipped window bounds.
        bin_ms: Width of a bin.

    Returns:
        ``a``, ``b``: rows ``slots[a:b]`` are whole bins inside the window
        (``slot >= start`` and ``slot + bin_ms <= end``). ``n_inside``: the
        number of whole bin positions inside, with or without a row.
        ``n_straddling``: bin positions that overlap the window without lying
        inside it (0, 1 or 2).
    """
    start = np.asarray(start, dtype=np.int64)
    end = np.asarray(end, dtype=np.int64)
    a = np.searchsorted(slots, start, "left")
    b = np.maximum(np.searchsorted(slots, end - bin_ms, "right"), a)
    first_inside = -(-start // bin_ms)
    last_inside = end // bin_ms
    n_inside = np.maximum(last_inside - first_inside, 0)
    overlapping = np.where(end > start, -(-end // bin_ms) - start // bin_ms, 0)
    return a, b, n_inside, overlapping - n_inside


def pooled(values: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Sum of ``values[a:b]`` for every window, without a loop. For counts."""
    total = np.concatenate([[0], np.cumsum(values, dtype=np.float64)])
    return total[b] - total[a]


def range_sums(values: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Sum of ``values[a:b]`` per window, each window summed on its own.

    For measured values: the rounding of one window never depends on another,
    and cumulative sums are never subtracted. Each window is reduced in place
    over ``values``, so overlapping windows cost no copy of their bins.
    """
    values, a, b = np.asarray(values), np.asarray(a), np.asarray(b)
    out = np.zeros(len(a), dtype=np.float64)
    if not len(values):
        return out
    # ``reduceat`` takes range starts below the length, so a window that ends
    # with the last bin needs one more place. It is in no window's sum.
    padded = np.concatenate([values, np.zeros(1, dtype=values.dtype)])
    for at in range(0, len(a), WINDOWS_AT_ONCE):
        first, last = a[at : at + WINDOWS_AT_ONCE], b[at : at + WINDOWS_AT_ONCE]
        keep = np.flatnonzero(last > first)
        if not len(keep):
            continue
        bounds = np.empty(2 * len(keep), dtype=np.intp)
        bounds[::2], bounds[1::2] = first[keep], last[keep]
        # Every second sum is of what lies between two windows: not used.
        with np.errstate(invalid="ignore", over="ignore"):
            out[at + keep] = np.add.reduceat(padded, bounds)[::2]
    return out


def equal_bin_means(
    values: np.ndarray, use: np.ndarray, a: np.ndarray, b: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Plain means of the used bins inside each window, and their number.

    Every used bin has the same weight, whatever its number of inputs. A window
    without one has no mean (NaN).
    """
    count = pooled(use, a, b).astype(np.int64)
    total = range_sums(np.where(use, values, 0.0), a, b)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan), count


def ratio(part: np.ndarray, whole: np.ndarray) -> np.ndarray:
    """``part / whole``, undefined (NaN) where the whole is zero."""
    return np.where(whole > 0, part / np.where(whole > 0, whole, 1), np.nan)
