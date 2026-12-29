"""Local clock windows for any sensor.

Everything is stored in UTC milliseconds. Local time is used only to find
where hours, days, weeks and times of day begin.

All windows are half-open: [start_ms, end_ms). A day can last 23, 24 or 25
hours. The repeated hour in autumn is two separate hours.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

MINUTE_MS = 60_000
HOUR_MS = 3_600_000
DAY_MS = 86_400_000
WEEKDAYS = [
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
]


def clock_minutes(text: str) -> int:
    """Returns minutes after midnight for a time written as "HH:MM"."""
    hour, minute = str(text).split(":")
    return int(hour) * 60 + int(minute)


class LocalClock:
    """The local clock over one period, to the minute.

    Parameters
    ----------
    start_ms, end_ms
        The period of interest.
    timezone
        An IANA name such as "America/New_York".
    pad_days
        Days to add on both sides, so that whole days and weeks that only
        partly overlap the period still have known limits.
    """

    def __init__(
        self,
        start_ms: int,
        end_ms: int,
        timezone: str,
        pad_days: int = 9,
    ):
        if end_ms <= start_ms:
            raise ValueError("end_ms must be greater than start_ms")

        self.start_ms = int(start_ms)
        self.end_ms = int(end_ms)
        self.timezone = timezone
        pad = pad_days * DAY_MS
        first = (self.start_ms - pad) // MINUTE_MS
        last = -(-(self.end_ms + pad) // MINUTE_MS)
        self._ms = np.arange(first, last + 1, dtype="int64") * MINUTE_MS
        utc = pd.DatetimeIndex(self._ms.astype("datetime64[ms]"), tz="UTC")
        naive = utc.tz_convert(timezone).tz_localize(None)
        local = naive.to_numpy().astype("datetime64[ms]").astype("int64")
        self._local_ms = local
        self._offset = local - self._ms
        # The clock can step back in autumn. Its running maximum never does,
        # so "the first time the clock reaches 02:00" has one answer.
        self._reached = np.maximum.accumulate(local)

    def first_instant(self, targets) -> np.ndarray:
        """
        Returns when the clock first reaches each local time.

        A time that is skipped in spring gives the moment just after the
        skip.
        """
        wanted = np.asarray(targets, dtype="datetime64[ms]").astype("int64")
        place = np.searchsorted(self._reached, wanted, side="left")
        if (place >= len(self._ms)).any() or (wanted < self._reached[0]).any():
            raise ValueError("A local time lies outside the prepared period.")
        return self._ms[place]

    def days(self, day_start: str) -> pd.DataFrame:
        """
        Lists the local days that overlap the period.

        Returns
        -------
        pandas.DataFrame
            day (the date on which it starts), day_index (0 for the first),
            and start_ms and end_ms of the whole day, not cut at the period.
        """
        shift = clock_minutes(day_start) * MINUTE_MS
        inside = (self._ms >= self.start_ms - MINUTE_MS) & (self._ms < self.end_ms)
        label = (self._reached[inside] - shift) // DAY_MS
        numbers = np.arange(label.min(), label.max() + 1, dtype="int64")
        dates = (numbers * DAY_MS).astype("datetime64[ms]")
        start = self.first_instant(dates + np.timedelta64(shift, "ms"))
        end = self.first_instant(dates + np.timedelta64(shift + DAY_MS, "ms"))
        table = pd.DataFrame(
            {
                "day": pd.DatetimeIndex(dates),
                "start_ms": start,
                "end_ms": end,
            }
        )
        table = table[
            (table["end_ms"] > self.start_ms) & (table["start_ms"] < self.end_ms)
        ].reset_index(drop=True)
        table.insert(1, "day_index", np.arange(len(table)))
        return table

    def day_bounds(self, dates, day_start: str) -> np.ndarray:
        """Returns the start of the local day of each date."""
        shift = np.timedelta64(clock_minutes(day_start) * MINUTE_MS, "ms")
        return self.first_instant(np.asarray(dates, dtype="datetime64[ms]") + shift)

    def hours(self, extra_cuts: Sequence[int] = ()) -> pd.DataFrame:
        """
        Lists local clock hours inside the period.

        An hour is cut where the time zone's offset changes, at the ends of
        the period, and at any extra cut, such as a day that starts at 04:30.

        Returns
        -------
        pandas.DataFrame
            start_ms, end_ms and clock_hour (0 to 23).
        """
        on_hour = self._local_ms % HOUR_MS == 0
        moved = np.append(False, np.diff(self._offset) != 0)
        marks = self._ms[on_hour | moved]
        cuts = np.unique(
            np.concatenate(
                [
                    marks,
                    np.asarray(list(extra_cuts), dtype="int64"),
                    [self.start_ms, self.end_ms],
                ]
            )
        )
        cuts = cuts[(cuts >= self.start_ms) & (cuts <= self.end_ms)]
        return pd.DataFrame(
            {
                "start_ms": cuts[:-1],
                "end_ms": cuts[1:],
                "clock_hour": self.clock_hour(cuts[:-1]),
            }
        )

    def clock_hour(self, times_ms) -> np.ndarray:
        """Returns the local clock hour of each time."""
        times = np.asarray(times_ms, dtype="int64")
        place = np.searchsorted(self._ms, times, side="right") - 1
        return (self._local_ms[place] // HOUR_MS % 24).astype("int64")

    def time_of_day(
        self, days: pd.DataFrame, day_start: str, start: str, end: str
    ) -> pd.DataFrame:
        """
        Places one daily clock window in each local day.

        A window belongs to the day in which it starts. It may pass midnight,
        and it may pass the start of the next local day.
        """
        begins, first, last = (
            clock_minutes(value) for value in (day_start, start, end)
        )
        # Minutes after the date's midnight. A start before the day's own
        # start belongs to the following morning.
        opens = first if first >= begins else first + 1440
        length = (last - first) % 1440 or 1440
        dates = days["day"].to_numpy().astype("datetime64[ms]")
        return pd.DataFrame(
            {
                "day": days["day"].to_numpy(),
                "day_index": days["day_index"].to_numpy(),
                "start_ms": self.first_instant(dates + np.timedelta64(opens, "m")),
                "end_ms": self.first_instant(
                    dates + np.timedelta64(opens + length, "m")
                ),
            }
        )


def blocks_of_days(
    clock: LocalClock,
    days: pd.DataFrame,
    day_start: str,
    *,
    length: int,
    anchor: str = "episode_start",
    first_observation_ms: int | None = None,
) -> pd.DataFrame:
    """
    Joins local days into consecutive blocks, such as weeks.

    Parameters
    ----------
    anchor
        "episode_start": the first block starts on the first local day.
        "first_observation": it starts on the day of the first observation.
        Without one, the first local day is used.
        A weekday name: every block starts on that weekday.

    Returns
    -------
    pandas.DataFrame
        block (0 for the block at the anchor, negative before it), and the
        limits of each whole block that overlaps the period.
    """
    first = days["day"].iloc[0]
    if anchor in WEEKDAYS:
        first -= pd.Timedelta(days=(first.weekday() - WEEKDAYS.index(anchor)) % 7)
    elif anchor == "first_observation":
        if first_observation_ms is not None:
            place = np.searchsorted(
                days["start_ms"].to_numpy(), first_observation_ms, "right"
            )
            first = days["day"].iloc[max(int(place) - 1, 0)]
    elif anchor != "episode_start":
        raise ValueError(f"Unknown block anchor: {anchor}")

    block = np.unique((days["day"] - first).dt.days.to_numpy() // length)
    starts = first + pd.to_timedelta(block * length, unit="D")
    ends = first + pd.to_timedelta((block + 1) * length, unit="D")
    return pd.DataFrame(
        {
            "block": block,
            "start_ms": clock.day_bounds(starts, day_start),
            "end_ms": clock.day_bounds(ends, day_start),
        }
    )


def rolling_days(days: pd.DataFrame, length: int) -> pd.DataFrame:
    """
    Lists windows of consecutive local days, one ending with each day.

    The first length - 1 windows would start before the first day, so they
    are not listed.
    """
    n = len(days) - length + 1
    if n <= 0:
        return pd.DataFrame(
            {"day": days["day"].iloc[:0], "start_ms": [], "end_ms": []}
        ).astype({"start_ms": "int64", "end_ms": "int64"})
    return pd.DataFrame(
        {
            "day": days["day"].to_numpy()[length - 1 :],
            "start_ms": days["start_ms"].to_numpy()[:n],
            "end_ms": days["end_ms"].to_numpy()[length - 1 :],
        }
    )
