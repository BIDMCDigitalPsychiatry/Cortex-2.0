"""Windows of one episode and the pooling of epoch summaries into them.

Everything is UTC milliseconds and half-open ``[start_ms, end_ms)``. Local
time, from the shared ``windows.local_time.LocalClock``, only says where
hours and study days begin.

Resolutions:

* ``minute``, ``five_minute``: UTC multiples of 60 s and 300 s. These are the
  local marks in every zone whose offset is a multiple of five minutes.
* ``hour``: local clock hours, cut where the offset changes and at day starts.
  The repeated autumn hour is two windows.
* ``day``: local study days from ``day_start``. A day lasts 23, 24 or 25 hours.
* ``elapsed_day``: 24 elapsed hours counted from the episode start. This is
  not a study day and the two never share a window id.
* ``study``: the whole episode.
* ``window``: supplied windows, clipped to the episode, never rounded.

Each window keeps its nominal bounds beside the clipped ones. Pooling uses
whole epochs inside the clipped window. An epoch that straddles an edge is
counted in ``n_epochs_straddling`` and left out; no epoch value is prorated.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from cortex2_engine.accelerometer.study.profile import EPOCH_MS, TimeSettings
from cortex2_engine.windows.local_time import DAY_MS, HOUR_MS, LocalClock

_FIXED = {"minute": 60_000, "five_minute": 300_000}
WINDOW_COLUMNS = (
    "resolution",
    "window_id",
    "start_ms",
    "end_ms",
    "nominal_start_ms",
    "nominal_end_ms",
    "local_date",
)


def _table(
    resolution: str, ids, start, end, lo: int, hi: int, dates=None
) -> pd.DataFrame:
    start = np.asarray(start, dtype=np.int64)
    end = np.asarray(end, dtype=np.int64)
    table = pd.DataFrame(
        {
            "resolution": resolution,
            "window_id": list(ids),
            "start_ms": np.clip(start, lo, hi),
            "end_ms": np.clip(end, lo, hi),
            "nominal_start_ms": start,
            "nominal_end_ms": end,
            "local_date": None if dates is None else list(dates),
        }
    )
    return table.astype({"local_date": object, "window_id": object})


def _utc_label(ms) -> list[str]:
    stamp = pd.to_datetime(np.asarray(ms, dtype=np.int64), unit="ms", utc=True)
    return list(stamp.strftime("%Y-%m-%dT%H:%M:%SZ"))


def episode_days(start_ms: int, end_ms: int, time: TimeSettings) -> pd.DataFrame:
    """Local study days overlapping the episode, whole and unclipped."""
    return LocalClock(start_ms, end_ms, time.timezone).days(time.day_start)


def build_windows(
    start_ms: int,
    end_ms: int,
    time: TimeSettings,
    supplied: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    """Builds the window table of every requested resolution.

    Args:
        start_ms, end_ms: The episode, half-open.
        time: Zone, day start and resolutions.
        supplied: ``window_id``, ``start_ms``, ``end_ms`` of supplied windows,
            for the ``window`` resolution.

    Returns:
        resolution -> table with :data:`WINDOW_COLUMNS`. ``start_ms`` and
        ``end_ms`` are clipped to the episode; a supplied window outside it
        has zero length.
    """
    lo, hi = int(start_ms), int(end_ms)
    if hi <= lo:
        raise ValueError("The episode must end after it starts.")
    clock = days = every = None
    out: dict[str, pd.DataFrame] = {}
    for resolution in time.resolutions:
        if resolution in _FIXED:
            step = _FIXED[resolution]
            first = np.arange(lo // step, -(-hi // step), dtype=np.int64) * step
            out[resolution] = _table(
                resolution, _utc_label(first), first, first + step, lo, hi
            )
        elif resolution == "study":
            out[resolution] = _table(resolution, ["study"], [lo], [hi], lo, hi)
        elif resolution == "elapsed_day":
            first = np.arange(lo, hi, DAY_MS, dtype=np.int64)
            ids = [f"elapsed_{i:04d}" for i in range(len(first))]
            out[resolution] = _table(resolution, ids, first, first + DAY_MS, lo, hi)
        elif resolution == "window":
            if supplied is None or supplied.empty:
                continue
            out[resolution] = _table(
                resolution,
                supplied["window_id"].astype(str),
                supplied["start_ms"],
                supplied["end_ms"],
                lo,
                hi,
            )
        else:
            if clock is None:
                # Padded, so an hour or day cut by the episode keeps its
                # whole nominal bounds beside the clipped ones.
                clock = LocalClock(lo - 2 * HOUR_MS, hi + 2 * HOUR_MS, time.timezone)
                every = clock.days(time.day_start)
                days = every[(every["end_ms"] > lo) & (every["start_ms"] < hi)]
            dates = days["day"].dt.strftime("%Y-%m-%d")
            if resolution == "day":
                out[resolution] = _table(
                    resolution, dates, days["start_ms"], days["end_ms"], lo, hi, dates
                )
            else:
                cuts = every["start_ms"].to_numpy()
                hours = clock.hours(extra_cuts=cuts)
                hours = hours[(hours["end_ms"] > lo) & (hours["start_ms"] < hi)]
                place = np.searchsorted(cuts, hours["start_ms"].to_numpy(), "right") - 1
                labels = every["day"].dt.strftime("%Y-%m-%d").to_numpy()
                out[resolution] = _table(
                    resolution,
                    _utc_label(hours["start_ms"]),
                    hours["start_ms"],
                    hours["end_ms"],
                    lo,
                    hi,
                    labels[np.maximum(place, 0)],
                )
    return out


def epoch_ranges(
    slots: np.ndarray, start, end, epoch_ms: int = EPOCH_MS
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Row ranges of the whole epochs inside each window.

    Args:
        slots: Sorted epoch starts that have a row.
        start, end: Clipped window bounds.

    Returns:
        ``a``, ``b``: rows ``slots[a:b]`` are whole epochs inside the window
        (``slot >= start`` and ``slot + epoch_ms <= end``). ``n_inside``: the
        number of whole epoch positions inside, with or without a row.
        ``n_straddling``: epoch positions that overlap the window without
        lying inside it (0, 1 or 2).
    """
    start = np.asarray(start, dtype=np.int64)
    end = np.asarray(end, dtype=np.int64)
    a = np.searchsorted(slots, start, "left")
    b = np.maximum(np.searchsorted(slots, end - epoch_ms, "right"), a)
    first_inside = -(-start // epoch_ms)
    last_inside = end // epoch_ms
    n_inside = np.maximum(last_inside - first_inside, 0)
    overlapping = np.where(end > start, -(-end // epoch_ms) - start // epoch_ms, 0)
    return a, b, n_inside, overlapping - n_inside


def pooled(values: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Sum of ``values[a:b]`` for every window, without a loop."""
    total = np.concatenate([[0], np.cumsum(values, dtype=np.float64)])
    return total[b] - total[a]


def supplied_for(
    supplied: pd.DataFrame | None, participant_id: str
) -> pd.DataFrame | None:
    """Supplied windows of one participant, or None."""
    if supplied is None:
        return None
    own = supplied[supplied["participant_id"].astype(str) == str(participant_id)]
    return (
        own.drop(columns="participant_id").reset_index(drop=True) if len(own) else None
    )


def load_supplied_windows(path) -> pd.DataFrame:
    """Reads analysis windows from a CSV file.

    Columns: ``participant_id``, ``window_id`` and either ``start_ms`` and
    ``end_ms`` or ``start_utc`` and ``end_utc`` (ISO 8601; without an offset,
    UTC). Bounds are kept to the millisecond.
    """
    table = pd.read_csv(path, dtype={"participant_id": str, "window_id": str})
    for name in ("start", "end"):
        if f"{name}_ms" not in table:
            if f"{name}_utc" not in table:
                raise ValueError(f"The window file has no {name}_utc column.")
            times = pd.to_datetime(table[f"{name}_utc"], utc=True, format="ISO8601")
            table[f"{name}_ms"] = times.dt.as_unit("ns").astype("int64") // 1_000_000
    missing: Sequence[str] = sorted(
        {"participant_id", "window_id"} - set(table.columns)
    )
    if missing:
        raise ValueError(f"The window file lacks {missing}.")
    if (table["end_ms"] <= table["start_ms"]).any():
        raise ValueError("A supplied window ends before it starts.")
    if table.duplicated(["participant_id", "window_id"]).any():
        raise ValueError("A window_id is repeated for one participant.")
    return table[["participant_id", "window_id", "start_ms", "end_ms"]]
