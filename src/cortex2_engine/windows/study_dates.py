"""Turns the dates of a study into exact bounds under a named clock policy.

Two policies exist, and no common start of the day is assumed:

* ``utc``: a date is a UTC date, midnight to midnight. ``utc_dates`` is another
  spelling. An instant with an offset is also accepted and used as it is.
  ``naive="utc"`` reads a time without an offset as such an instant.
* ``local_days``: a date is a local study day that starts at ``day_start`` in a
  named zone. Only plain dates are accepted. A day lasts 23, 24 or 25 hours.

An end date that is *inclusive* belongs to the interval, so the interval ends
where the next date starts. This is applied once, to dates only: an instant or
an exclusive end is never moved by a day.

A time is never taken for a date, midnight included: ``2025-03-09T00:00:00`` and
a pandas timestamp are times. A date is ``2025-03-09`` or a date without a time.

Clock changes follow ``LocalClock``: a day start that the clock skips in spring
is the first moment after the skip, and one that comes twice in autumn is the
first of the two. Each boundary is found on its own.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from cortex2_engine.io.study_tables import (
    StudyInputError,
    require_columns,
    rows_text,
)
from cortex2_engine.windows.bounds import (
    NaivePolicy,
    check_order,
    moments,
    naive_text,
)
from cortex2_engine.windows.local_time import DAY_MS, LocalClock

DATE_MODES = ("utc", "local_days")
_ALIASES = {"utc_dates": "utc"}
#: How a bound was given, for records.
READ_AS_UTC = "instant_read_as_utc"
_KINDS = {"date": "date", "instant": "instant", "naive": READ_AS_UTC}
_CLOCK_TIME = re.compile(r"([01]?\d|2[0-3]):[0-5]\d")


def date_mode(name: str) -> str:
    """The date mode that a setting names; ``utc_dates`` is ``utc``."""
    return _ALIASES.get(name, name)


@dataclass(frozen=True)
class ClockPolicy:
    """How study dates become instants.

    Attributes:
        date_mode: ``utc`` or ``local_days``.
        timezone, day_start: The zone and wall time at which a study day
            starts. With ``utc`` they do not move the bounds.
        end_date_inclusive: Whether an end date belongs to the interval.
        naive: What an instant without an offset means, in ``utc`` mode.
    """

    date_mode: str
    timezone: str
    day_start: str
    end_date_inclusive: bool = True
    naive: NaivePolicy = "reject"

    def __post_init__(self):
        object.__setattr__(self, "date_mode", date_mode(self.date_mode))
        if self.date_mode not in DATE_MODES:
            raise StudyInputError(f"Study dates must be one of {DATE_MODES}.")
        if self.naive not in ("reject", "utc"):
            raise StudyInputError("naive_timestamps must be reject or utc.")
        if _CLOCK_TIME.fullmatch(str(self.day_start)) is None:
            raise StudyInputError("day_start must be a time from 00:00 to 23:59.")
        try:
            pd.Timestamp(0, tz="UTC").tz_convert(self.timezone)
        except Exception:  # noqa: BLE001 - the type depends on the zone library
            raise StudyInputError(
                "The time zone is unknown. Use an IANA name such as America/New_York."
            ) from None

    def record(self) -> dict:
        """The policy as it applies: UTC dates start at midnight UTC."""
        out = asdict(self)
        if self.date_mode == "utc":
            out.update(timezone="UTC", day_start="00:00")
        return out


def study_bounds(
    table: pd.DataFrame, start: str, end: str, policy: ClockPolicy, what: str
) -> pd.DataFrame:
    """Reads start and end of every study period.

    Args:
        table: From ``io.study_tables.read_input_table``.
        start, end: The names of the two columns.
        policy: The clock policy.
        what: What messages call the table.

    Returns:
        For ``start`` and ``end``: ``<side>_ms``, ``<side>_given`` (the date, or
        the instant in UTC) and ``<side>_kind`` (``date``, ``instant`` or
        ``instant_read_as_utc``).

    Raises:
        StudyInputError: A bound is missing or unusable, a local study date
            holds a time, or a period does not end after it starts.
    """
    require_columns(table, [start, end], what)
    out: dict[str, list] = {}
    starts: dict[int, int] = {}

    def day_start(ms: int) -> int:
        if policy.date_mode == "utc":
            return ms
        if ms not in starts:
            clock = LocalClock(ms, ms + DAY_MS, policy.timezone)
            date = [np.datetime64(ms, "ms")]
            starts[ms] = int(clock.day_bounds(date, policy.day_start)[0])
        return starts[ms]

    for side, name in (("start", start), ("end", end)):
        found = moments(table, name, what)
        missing = [f is None for f in found]
        if any(missing):
            raise StudyInputError(
                f"{name} in the {what} table is missing in {rows_text(missing)}."
            )
        timed = [kind != "date" for kind, _ in found]
        if policy.date_mode == "local_days" and any(timed):
            raise StudyInputError(
                f"{name} in the {what} table must hold plain dates when study_dates "
                f"is local_days, and holds a time in {rows_text(timed)}. "
                "Write a date as YYYY-MM-DD, or use study_dates: utc for instants."
            )
        loose = [kind == "naive" for kind, _ in found]
        if any(loose) and policy.naive != "utc":
            raise StudyInputError(naive_text(name, what, rows_text(loose)))
        extra = DAY_MS if side == "end" and policy.end_date_inclusive else 0
        out[f"{side}_ms"] = [
            day_start(ms + extra) if kind == "date" else ms for kind, ms in found
        ]
        out[f"{side}_kind"] = [_KINDS[kind] for kind, _ in found]
        out[f"{side}_given"] = [_text(kind, ms) for kind, ms in found]
    check_order(out["start_ms"], out["end_ms"], what)
    return pd.DataFrame(out)


def _text(kind: str, ms: int) -> str:
    stamp = pd.Timestamp(ms, unit="ms")
    if kind == "date":
        return stamp.strftime("%Y-%m-%d")
    return stamp.isoformat(timespec="milliseconds") + "Z"
