"""Observation quality of ambient light recording, by device and window.

The tables describe how, when and how often the sensor reported. They do not
describe how light or dark it was, and no eligibility rule is applied here.

Every figure rests on readings that were observed:

* fractions are of readings, never of time, and undefined without a reading;
* occupancy says which fixed UTC bins hold a reading. It expects no cadence and
  an occupied bin is not a covered one;
* gaps and bouts run from reading to reading. The time between is not known.

Every window is made of whole saved segments. A window whose edges do not fall
on segment edges is refused, never approximated.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from cortex2_engine.quality.ambient_light_config import AmbientLightConfig
from cortex2_engine.quality.ambient_light_preprocessing import (
    INVALID_REASONS,
)
from cortex2_engine.quality.ambient_light_segments import (
    NO_TIME,
    SegmentSums,
    class_column,
    overlaps,
)
from cortex2_engine.quality.ambient_light_tables import (
    HOUR_FIELDS,
    QUALITY_FIELDS,
)
from cortex2_engine.quality.common_fields import (
    account,
    account_words,
    common_windows,
    count_words,
    declared_availability,
)
from cortex2_engine.windows.intervals import (
    _quantiles as quantiles_of_counts,
)
from cortex2_engine.windows.intervals import (
    clip_bounds,
    overlap_ms,
)
from cortex2_engine.windows.local_time import (
    LocalClock,
    blocks_of_days,
    rolling_days,
)
from cortex2_engine.windows.pooling import ratio

WINDOW_KEYS = ["resolution", "window_id", "start_ms", "end_ms"]
#: Measures that a window can have: zero_fraction and color_valid_fraction.
N_MEASURES = 2
#: Values of runs and gaps, over all windows of a batch, that are sorted at once.
PAIRS_AT_ONCE = 1 << 14
#: Bytes per such value: eight arrays of eight bytes and the sort's own.
_BYTES_PER_PAIR = 96
#: States in which nothing is known, so every count is null. In the others an
#: empty window really holds no reading.
UNKNOWN_STATES = ("no_source_file", "source_unreadable", "outside_episode")
_WHOLE_SOURCE = ("no_source_file", "source_unreadable", "source_empty")
_QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)

#: Common category of each light state.
STATE_CATEGORIES: Mapping[str, str] = {
    "observed": "included",
    "observed_outside_declared_source": "outside_source",
    "only_unusable_observations": "invalid_observation",
    "no_observation": "no_observation",
    "no_source_file": "no_source",
    "source_unreadable": "failed_read",
    "source_empty": "no_observation",
    "outside_declared_source": "outside_source",
    "outside_episode": "outside_request",
}


# Windows ------------------------------------------------------------------


def _utc(ms) -> list[str]:
    stamp = pd.to_datetime(np.asarray(ms, dtype="int64"), unit="ms", utc=True)
    return list(stamp.strftime("%Y-%m-%dT%H:%M:%SZ"))


def _dates(days) -> list[str]:
    return list(pd.DatetimeIndex(days).strftime("%Y-%m-%d"))


class EpisodeWindows:
    """
    All windows of one episode under one set of time settings.

    Attributes
    ----------
    days, calendar_days
        Local days by the configured day start and by midnight, whole.
    hours
        Local clock hours, cut at day starts, at changes of the clock and at
        the episode's ends.
    tables
        One table per resolution: window_id, limits inside the episode, nominal
        limits, and what the window belongs to. A supplied window outside the
        episode is kept and has no length.
    """

    def __init__(
        self,
        start_ms: int,
        end_ms: int,
        config: AmbientLightConfig,
        *,
        first_observation_ms: int | None = None,
        supplied: pd.DataFrame | None = None,
        source_bounds: tuple[int | None, int | None] = (None, None),
    ):
        time = config.time
        self.start_ms, self.end_ms = int(start_ms), int(end_ms)
        self.source_bounds = source_bounds
        self.clock = LocalClock(
            start_ms,
            end_ms,
            time.timezone,
            pad_days=max(9, (time.rolling_days or 0) + 2),
        )
        self.days = self.clock.days(time.day_start)
        self.calendar_days = self.clock.days("00:00")
        self.time_of_day, self.calendar_time_of_day = (
            {
                name: self.clock.time_of_day(days, day_start, w.start, w.end)
                for name, w in time.time_of_day.items()
            }
            for days, day_start in (
                (self.days, time.day_start),
                (self.calendar_days, "00:00"),
            )
        )
        self.hours = self.clock.hours(self.days["start_ms"])
        self.tables = {
            name: self._finish(name, self._windows(name, config, first_observation_ms))
            for name in time.resolutions
        }
        if supplied is not None and len(supplied):
            table = supplied.reset_index(drop=True)
            self.tables["window"] = self._finish("window", table)

    def _windows(self, name: str, config, first_ms) -> pd.DataFrame:
        time = config.time
        if name == "minute":
            step = 60_000
            first = np.arange(self.start_ms // step, -(-self.end_ms // step)) * step
            table = pd.DataFrame({"start_ms": first, "end_ms": first + step})
            return table.assign(window_id=_utc(first))
        if name == "hour":
            # The nominal limits of an hour cut by the episode are whole hours.
            wide = LocalClock(
                self.start_ms - 7_200_000,
                self.end_ms + 7_200_000,
                time.timezone,
                pad_days=2,
            )
            every = wide.days(time.day_start)
            table = wide.hours(every["start_ms"])
            table = self._inside(table)
            place = np.searchsorted(every["start_ms"], table["start_ms"], "right") - 1
            return table.assign(
                window_id=_utc(table["start_ms"]),
                local_date=np.asarray(_dates(every["day"]))[np.maximum(place, 0)],
            )
        if name in ("day", "calendar_day"):
            table = self.days if name == "day" else self.calendar_days
            dates = _dates(table["day"])
            return table.assign(window_id=dates, local_date=dates)
        if name == "time_of_day":
            table = pd.concat(
                [part.assign(time_of_day=k) for k, part in self.time_of_day.items()],
                ignore_index=True,
            )
            table = self._inside(table)
            dates = _dates(table["day"])
            names = [f"{d}/{k}" for d, k in zip(dates, table["time_of_day"])]
            return table.assign(window_id=names, local_date=dates)
        if name == "week":
            table = blocks_of_days(
                self.clock,
                self.days,
                time.day_start,
                length=7,
                anchor=time.week_start,
                first_observation_ms=first_ms,
            )
            state = "fixed"
            if time.week_start == "first_observation":
                state = "not_established" if first_ms is None else "established"
            return table.assign(
                window_id=[f"week_{b:+04d}" for b in table["block"]],
                anchor=time.week_start,
                anchor_state=state,
            )
        if name == "rolling":
            table = rolling_days(self.days, time.rolling_days)
            return table.assign(window_id=_dates(table["day"]))
        return pd.DataFrame(
            {
                "start_ms": [self.start_ms],
                "end_ms": [self.end_ms],
                "window_id": "episode",
            }
        )

    def _inside(self, table: pd.DataFrame) -> pd.DataFrame:
        inside = (table["end_ms"] > self.start_ms) & (table["start_ms"] < self.end_ms)
        return table[inside].reset_index(drop=True)

    def _finish(self, name: str, table: pd.DataFrame) -> pd.DataFrame:
        first = table["start_ms"].to_numpy(dtype="int64")
        last = table["end_ms"].to_numpy(dtype="int64")
        start, end = clip_bounds(first, last, self.start_ms, self.end_ms)
        out = pd.DataFrame(
            {
                "resolution": name,
                "window_id": table["window_id"].astype(str),
                "start_ms": start,
                "end_ms": end,
                "nominal_start_ms": first,
                "nominal_end_ms": last,
                "is_clipped": (start != first) | (end != last),
            }
        )
        for column in ("local_date", "time_of_day", "anchor", "anchor_state"):
            out[column] = table[column].astype(object) if column in table else None
        if "min_eligible_days" in table:
            out["min_eligible_days"] = table["min_eligible_days"].to_numpy()
        return out

    def edges(self) -> np.ndarray:
        """Returns every edge inside the episode that some table needs."""
        parts = [self.hours, self.days, self.calendar_days]
        parts += self.time_of_day.values()
        parts += self.calendar_time_of_day.values()
        parts += self.tables.values()
        bounds = [b for b in self.source_bounds if b is not None]
        edges = np.unique(
            np.concatenate(
                [np.asarray(bounds, dtype="int64")]
                + [part[c].to_numpy() for part in parts for c in ("start_ms", "end_ms")]
            )
        ).astype("int64")
        return edges[(edges > self.start_ms) & (edges < self.end_ms)]

    def days_for(self, resolution: str) -> tuple[pd.DataFrame, dict]:
        """Returns the days, and times of day, that a resolution counts."""
        if resolution == "calendar_day":
            return self.calendar_days, self.calendar_time_of_day
        return self.days, self.time_of_day


# Sums over windows ----------------------------------------------------------


def grouped_bytes(n_windows: int) -> int:
    """Most scratch memory of ``_grouped`` besides a copy of its values."""
    return PAIRS_AT_ONCE * _BYTES_PER_PAIR + 48 * int(n_windows)


def _grouped(first, last, values) -> tuple[np.ndarray, np.ndarray]:
    """Returns the median and maximum of values[first:last] per window.

    Windows may overlap in any way, so their values together can be far more than
    the values. They are taken in batches of ``PAIRS_AT_ONCE`` values; a window
    with more is worked on alone, from one copy of its own values.
    """
    count = last - first
    median = np.full(len(first), np.nan)
    highest = np.full(len(first), np.nan)
    large = count > PAIRS_AT_ONCE
    for i in np.flatnonzero(large):
        own, middle = values[first[i] : last[i]].copy(), (count[i] - 1) // 2
        own.partition([middle, count[i] // 2])
        median[i] = (own[middle] + own[count[i] // 2]) / 2
        highest[i] = own.max()
    small = np.flatnonzero((count > 0) & ~large)
    ends = np.cumsum(count[small])
    at = 0
    while at < len(small):
        before = ends[at - 1] if at else 0
        to = int(np.searchsorted(ends, before + PAIRS_AT_ONCE, side="right"))
        some = small[at:to]
        median[some], highest[some] = _sorted_batch(first[some], count[some], values)
        at = to
    return median, highest


def _sorted_batch(first, count, values) -> tuple[np.ndarray, np.ndarray]:
    """Median and maximum of windows that each hold a value."""
    window = np.repeat(np.arange(len(first)), count)
    start = np.cumsum(count) - count
    own = values[first[window] + np.arange(len(window)) - start[window]]
    own = own[np.lexsort((own, window))]
    median = (own[start + (count - 1) // 2] + own[start + count // 2]) / 2
    return median, own[start + count - 1]


def _time_inside(start, end, spans: pd.DataFrame) -> np.ndarray:
    """Time of sorted, separate spans inside each window, without a list of pairs."""
    opens = spans["start_ms"].to_numpy(dtype="int64")
    closes = spans["end_ms"].to_numpy(dtype="int64")
    if not len(opens):
        return np.zeros(len(start), dtype="int64")
    total = np.append(0, np.cumsum(closes - opens))

    def before(time) -> np.ndarray:
        begun = np.searchsorted(opens, time, side="right")
        ahead = closes[np.maximum(begun - 1, 0)] - time
        return total[begun] - np.where(begun > 0, np.maximum(ahead, 0), 0)

    return np.where(end > start, before(end) - before(start), 0)


def gaps_between(bouts: pd.DataFrame) -> pd.DataFrame:
    """
    Returns the silences between bouts.

    Both ends are readings, so time before the first and after the last
    reading is not a gap.
    """
    return pd.DataFrame(
        {
            "start_ms": bouts["end_ms"].to_numpy()[:-1],
            "end_ms": bouts["start_ms"].to_numpy()[1:],
        }
    )


def _occupancy(sums: SegmentSums, start, end, step_ms: int) -> dict:
    """
    Which UTC bins of each window hold an admitted reading.

    Bins are the multiples of step_ms. A bin that the window cuts counts with
    what lies inside the window. Extra segment edges do not change the bins.
    """
    code = sums.table["start_ms"].to_numpy() // step_ms
    seen = sums.table["n_valid"].to_numpy() > 0
    first, last = sums.place(start), sums.place(end)
    touched = np.where(end > start, -(-end // step_ms) - start // step_ms, 0)
    whole = np.maximum(end // step_ms - -(-start // step_ms), 0)
    rows = np.zeros((3, len(start)), dtype="int64")
    for i in np.flatnonzero(end > start):
        a, b = first[i], last[i]
        opening = np.flatnonzero(np.r_[True, code[a + 1 : b] != code[a : b - 1]])
        occupied = np.logical_or.reduceat(seen[a:b], opening)
        change = np.flatnonzero(np.diff(np.r_[True, occupied, True]))
        runs = change[1::2] - change[::2]
        rows[:, i] = occupied.sum(), len(runs), runs.max(initial=0)
    return {
        "n_occupancy_bins": touched,
        "n_occupancy_bins_cut": touched - whole,
        "n_occupancy_bins_occupied": rows[0],
        "occupancy_fraction": ratio(rows[0], touched),
        "n_empty_bin_runs": rows[1],
        "longest_empty_bin_run": rows[2],
    }


def _hour_pieces(start, end, hours, days, sums: SegmentSums, bounds) -> pd.DataFrame:
    """
    Cuts windows into the parts of clock hours of single days.

    An hour that a window cuts counts only with the part inside the window. The
    figures that eligibility uses are of the part inside the declared source;
    n_all is of the whole part.
    """
    window, day, start, end = overlaps(start, end, days["start_ms"], days["end_ms"])
    piece, _, start, end = overlaps(start, end, hours["start_ms"], hours["end_ms"])
    low, high = bounds
    a = start if low is None else np.maximum(start, min(low, sums.edges[-1]))
    b = end if high is None else np.minimum(end, max(high, sums.edges[0]))
    outside = b <= a
    a, b = np.where(outside, start, a), np.where(outside, start, b)
    return pd.DataFrame(
        {
            "window": window[piece],
            "day_index": days["day_index"].to_numpy()[day[piece]],
            "n_valid": sums.between("n_valid", a, b),
            "color_valid_n": sums.between("color_valid_n", a, b),
            "is_outside_source": outside,
            "n_all": sums.between("n_valid", start, end),
        }
    )


def count_hour_pieces(start, end, layout: EpisodeWindows, resolution: str) -> int:
    """How many rows ``_hour_pieces`` makes for the windows, without making them."""
    start, end = (np.asarray(t, dtype="int64") for t in (start, end))
    hours, (days, times) = layout.hours, layout.days_for(resolution)
    total = 0
    for table in (days, *times.values()):
        # Hours cut by days: at most one part for each of either.
        _, _, a, b = overlaps(
            table["start_ms"], table["end_ms"], hours["start_ms"], hours["end_ms"]
        )
        first, last = np.searchsorted(b, start, "right"), np.searchsorted(a, end)
        total += int(np.maximum(last - first, 0).sum())
    return total


def _dispersion(pieces: pd.DataFrame, n_windows: int) -> np.ndarray:
    """
    Says how evenly readings are spread over a window's clock hours.

    Entropy of the hours' shares of readings, divided by its highest possible
    value. Missing with fewer than two hours or without a reading.
    """
    window = pieces["window"].to_numpy()
    n = pieces["n_all"].to_numpy(dtype="float64")
    total = np.bincount(window, n, minlength=n_windows)
    count = np.bincount(window, minlength=n_windows)
    share = n[n > 0] / total[window[n > 0]]
    entropy = np.bincount(window[n > 0], -share * np.log(share), minlength=n_windows)
    known = (count > 1) & (total > 0)
    result = np.full(n_windows, np.nan)
    result[known] = np.clip(entropy[known] / np.log(count[known]), 0, 1)
    return result


def _first_and_last(sums: SegmentSums, first, last) -> tuple[list, list]:
    """Time of the first and last admitted reading of each window."""
    held = np.flatnonzero(sums.table["first_ms"].to_numpy() != NO_TIME)
    a, b = np.searchsorted(held, first), np.searchsorted(held, last)
    out = []
    for column, place in (("first_ms", a), ("last_ms", b - 1)):
        times = sums.table[column].to_numpy()
        out.append(
            [
                int(times[held[p]]) if y > x else None
                for p, x, y in zip(place, a, b, strict=True)
            ]
        )
    return out[0], out[1]


def _states(total, source_state: str, outside_source, no_length) -> np.ndarray:
    seen = total["n_valid"] > 0
    if source_state in _WHOLE_SOURCE:
        state = np.full(len(seen), source_state, dtype=object)
    else:
        unusable = total["n_invalid"] + total["n_conflicts"] > 0
        state = np.select(
            [seen, unusable],
            ["observed", "only_unusable_observations"],
            default="no_observation",
        ).astype(object)
    # A declaration is no proof. Readings that contradict it stay visible.
    if source_state not in ("no_source_file", "source_unreadable"):
        state[outside_source & ~seen] = "outside_declared_source"
        state[outside_source & seen] = "observed_outside_declared_source"
    state[no_length] = "outside_episode"
    return state


def summarize_windows(
    windows: pd.DataFrame,
    resolution: str,
    saved: Mapping[str, pd.DataFrame],
    layout: EpisodeWindows,
    *,
    source_state: str,
    segment_minutes: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Calculates every quality measure for each window of one device.

    Parameters
    ----------
    windows
        A table of layout.tables.
    saved
        segments, bouts and zero_runs of the device.
    source_state
        What was found for the episode before looking at any window.

    Returns
    -------
    tuple
        One row per window (ambient_light_tables.QUALITY_FIELDS), and the hour
        pieces that eligibility needs, which are empty for minutes.
    """
    sums = SegmentSums(saved["segments"])
    n = len(windows)
    start = windows["start_ms"].to_numpy(dtype="int64")
    end = windows["end_ms"].to_numpy(dtype="int64")
    first, last = sums.place(start), sums.place(end)
    columns = [
        c for c in sums.table if c.endswith("_n") and not c.startswith("interval_class")
    ]
    columns += [c for c in sums.table if c.startswith("n_")]
    columns += ["interval_ms", "interval_ms2"]
    total = {
        c: sums.between(c, start, end) for c in columns if c != "repeat_run_longest_n"
    }
    low, high = layout.source_bounds
    status, available = declared_availability(start, end, low, high)
    outside_source = np.isin(status, ("outside_declared_start", "outside_declared_end"))
    if low is None and high is None:
        n_outside = pd.array([pd.NA] * n, dtype="Int64")
    else:
        a = start if low is None else np.clip(low, start, end)
        b = end if high is None else np.clip(high, a, end)
        n_outside = total["n_valid"] - sums.between("n_valid", a, b)

    valid = total["n_valid"]
    count, summed = total["interval_n"], total["interval_ms"] / 1000
    spread = total["interval_ms2"] / 1e6 - np.nan_to_num(ratio(summed**2, count))
    first_ms, last_ms = _first_and_last(sums, first, last)
    longest = sums.table["repeat_run_longest_n"].to_numpy()
    measures = {
        **{k: v for k, v in total.items() if k in QUALITY_FIELDS},
        "n_valid_outside_declared": n_outside,
        "n_observed": valid + total["n_times_conflict"] + total["n_times_invalid"],
        "first_reading_ms": first_ms,
        "last_reading_ms": last_ms,
        "zero_fraction": ratio(total["zero_n"], valid),
        "color_valid_fraction": ratio(total["color_valid_n"], valid),
        "interval_mean_ms": ratio(total["interval_ms"], count),
        "interval_sd_ms": 1000 * np.sqrt(np.maximum(ratio(spread, count - 1), 0)),
        "bout_rate_hz": ratio(count, summed),
        **_occupancy(sums, start, end, segment_minutes * 60_000),
        "repeat_fraction": ratio(total["repeat_n"], total["adjacent_n"]),
        "repeat_run_longest_n": np.array(
            [longest[a:b].max(initial=0) for a, b in zip(first, last, strict=True)],
            dtype="int64",
        ),
        "boundary_fraction": ratio(total["boundary_n"], valid),
    }

    # Bouts, gaps and runs of zeros count, whole, in the window they start in.
    bouts, gaps = saved["bouts"], gaps_between(saved["bouts"])
    for name, table, unit in (
        ("bout", bouts, "ms"),
        ("gap", gaps, "ms"),
        ("zero_run", saved["zero_runs"], "readings"),
    ):
        opens = table["start_ms"].to_numpy()
        a, b = np.searchsorted(opens, start), np.searchsorted(opens, end)
        values = (
            table["samples"] if unit == "readings" else table["end_ms"] - opens
        ).to_numpy()
        median, highest = _grouped(a, b, values)
        measures |= {
            f"n_{name}s_started": b - a,
            f"{name}_median_{unit}": median,
            f"{name}_longest_{unit}": highest,
        }
    measures["gap_ms"] = _time_inside(start, end, gaps)
    if len(bouts):
        measures["edge_silence_ms"] = overlap_ms(
            start, end, None, int(bouts["start_ms"].iloc[0])
        ) + overlap_ms(start, end, int(bouts["end_ms"].iloc[-1]), None)
    else:
        measures["edge_silence_ms"] = end - start

    pieces = pd.DataFrame()
    if resolution != "minute":
        days, times = layout.days_for(resolution)
        parts = [
            _hour_pieces(
                start, end, layout.hours, table, sums, layout.source_bounds
            ).assign(inside=name)
            for name, table in {"any": days, **times}.items()
        ]
        whole = parts[0]
        seen = whole["n_all"] > 0
        by_day = seen.groupby([whole["window"], whole["day_index"]]).any()
        by_day = by_day.groupby("window")
        measures |= {
            "n_hours": np.bincount(whole["window"], minlength=n),
            "n_hours_with_reading": np.bincount(
                whole["window"], seen, minlength=n
            ).astype("int64"),
            "n_days": by_day.size().reindex(range(n), fill_value=0).to_numpy(),
            "n_days_with_reading": by_day.sum()
            .reindex(range(n), fill_value=0)
            .to_numpy(),
            "reading_dispersion": _dispersion(whole, n),
        }
        pieces = pd.concat(parts, ignore_index=True).drop(columns="n_all")

    state = _states(total, source_state, outside_source, end <= start)
    unknown = np.isin(state, UNKNOWN_STATES)
    out = windows.drop(columns="min_eligible_days", errors="ignore").copy()
    out["window_ms"] = end - start
    out["observation_state"] = state
    out["source_status"] = status
    out["source_available_ms"] = available
    out["occupancy_bin_ms"] = segment_minutes * 60_000
    for name, (dtype, _, _) in QUALITY_FIELDS.items():
        if name in out:
            continue
        if name in HOUR_FIELDS and resolution == "minute":
            values = [None] * n
        else:
            values = measures[name]
        out[name] = pd.Series(pd.array(values, dtype=dtype)).mask(unknown)
    return out, pieces


def common_window_table(quality: pd.DataFrame) -> pd.DataFrame:
    """The common fields of one device's windows of one resolution.

    A light reading is a point, so no time is supported and none is estimated.
    No cadence is expected, so no bins are either: occupancy is in the sensor's
    own table. The assessed time is the time of the window, because a source
    that was read was read for all of it.
    """
    known = ~quality["n_valid"].isna()
    readings = quality["n_valid"].fillna(0).to_numpy(dtype="int64")
    table = common_windows(
        requested_ms=quality["window_ms"].to_numpy(),
        is_partial=quality["is_clipped"].to_numpy(),
        source_status=quality["source_status"].astype(object).to_numpy(),
        source_available_ms=quality["source_available_ms"].array,
        sensor_state=quality["observation_state"].astype(object).to_numpy(),
        state_categories=STATE_CATEGORIES,
        n_measures=N_MEASURES,
        n_measures_computable=np.where(readings > 0, N_MEASURES, 0),
        assessed_ms=quality["window_ms"].astype("Int64").where(known).array,
        n_observed=quality["n_observed"].array,
        n_valid=quality["n_valid"].array,
        credits_time=False,
    )
    return pd.concat([quality[WINDOW_KEYS].reset_index(drop=True), table], axis=1)


# Accounting -----------------------------------------------------------------


def reading_accounts(reading: Mapping[str, Any]) -> list[dict[str, Any]]:
    """What became of the rows that were read for an episode."""
    return account(
        "source_rows",
        "rows",
        reading["rows_read"],
        [
            ("included", "delivered", reading["rows_delivered"]),
            ("unusable_time", "without_time", reading["rows_without_time"]),
            ("outside_request", "outside_episode", reading["rows_outside_episode"]),
        ],
    )


def device_accounts(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    """What became of one device's rows, and of its distinct times."""
    n_times = row["n_valid"] + row["n_times_conflict"] + row["n_times_invalid"]
    return [
        *account(
            "delivered_rows",
            "rows",
            row["rows_in_episode"],
            [
                ("included", "admitted_reading", row["n_valid"]),
                ("duplicate", "exact_repeat", row["n_repeats"]),
                ("ineligible", "conflicting_reading", row["n_conflicts"]),
                *(
                    ("invalid_observation", f"lux_{name}", row[f"lux_{name}"])
                    for name in INVALID_REASONS
                ),
            ],
        ),
        *account(
            "observed_times",
            "timestamps",
            n_times,
            [
                ("included", "admitted_reading", row["n_valid"]),
                ("ineligible", "conflicting_reading", row["n_times_conflict"]),
                ("invalid_observation", "no_usable_lux", row["n_times_invalid"]),
            ],
        ),
    ]


def state_accounts(state: pd.Series, resolution: str) -> list[dict[str, Any]]:
    """One device's windows by their observation state."""
    out = []
    for counts in count_words(state).values():
        out += account_words(
            "windows",
            "windows",
            counts,
            len(state),
            STATE_CATEGORIES,
            resolution=resolution,
        )
    return out


# Whole-episode tables -------------------------------------------------------


def interval_classes(
    windows: pd.DataFrame, segments: pd.DataFrame, edges_s, unknown
) -> pd.DataFrame:
    """
    Counts sampling intervals by class, for each window.

    All intervals are counted, including gaps. An interval belongs to the
    window of its first reading.
    """
    sums = SegmentSums(segments)
    start, end = windows["start_ms"], windows["end_ms"]
    counts = np.column_stack(
        [sums.between(class_column(i), start, end) for i in range(len(edges_s))]
    )
    total = counts.sum(axis=1)
    row, column = (part.ravel() for part in np.indices(counts.shape))
    limits = np.append(np.asarray(edges_s, dtype="float64") * 1000, np.inf)
    hidden = np.asarray(unknown, dtype=bool)[row]
    out = windows[WINDOW_KEYS].iloc[row].reset_index(drop=True)
    out["from_ms"], out["to_ms"] = limits[column], limits[column + 1]
    out["n"] = pd.Series(counts.ravel()).astype("Int64").mask(hidden)
    out["fraction"] = pd.Series(ratio(counts.ravel(), total[row])).mask(hidden)
    return out


def duration_classes(bouts: pd.DataFrame, edges_s) -> pd.DataFrame:
    """Counts bouts and gaps of the episode by length."""
    parts = []
    limits = np.append(np.asarray(edges_s, dtype="float64") * 1000, np.inf)
    size = len(limits) - 1
    for kind, table in (("bout", bouts), ("gap", gaps_between(bouts))):
        length = (table["end_ms"] - table["start_ms"]).to_numpy(dtype="int64")
        place = np.searchsorted(limits, length, side="right") - 1
        parts.append(
            pd.DataFrame(
                {
                    "kind": kind,
                    "from_ms": limits[:-1],
                    "to_ms": limits[1:],
                    "n": np.bincount(place, minlength=size),
                    "elapsed_ms": np.bincount(place, length, minlength=size).astype(
                        "int64"
                    ),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def _quantiles(values: pd.Series, counts: pd.Series, q) -> np.ndarray:
    if not len(values):
        return np.full(len(q), np.nan)
    return quantiles_of_counts(values.to_numpy(), counts.to_numpy(), q)


def sampling_row(saved: Mapping[str, pd.DataFrame]) -> dict[str, Any]:
    """
    Describes sampling and value repetition of one device over the episode.

    Interval quantiles use intervals inside bouts only and are exact.
    """
    intervals, runs = saved["interval_counts"], saved["repeat_runs"]
    quantiles = _quantiles(intervals["interval_ms"], intervals["n"], _QUANTILES)
    found = saved["concentration"].iloc[0]
    positive = int(found["positive_n"])
    return {
        **{
            f"interval_p{round(q * 100):02d}_ms": value
            for q, value in zip(_QUANTILES, quantiles, strict=True)
        },
        "repeat_runs_n": int(runs["n"].sum()),
        "repeat_run_median_n": _quantiles(runs["samples"], runs["n"], [0.5])[0],
        "positive_n": positive,
        "distinct_positive_n": int(found["distinct_positive_n"]),
        "most_common_positive_fraction": (
            found["most_common_positive_n"] / positive if positive else np.nan
        ),
        "at_own_maximum_n": int(found["at_own_maximum_n"]),
        "own_maximum_is_boundary": bool(found["own_maximum_is_boundary"]),
    }
