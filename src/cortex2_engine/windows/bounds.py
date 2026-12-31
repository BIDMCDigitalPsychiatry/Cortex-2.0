"""Time bounds of study tables: whole UTC milliseconds, half-open.

Every interval is ``[start_ms, end_ms)``. A table gives an endpoint as
milliseconds (``<name>_ms``), as an ISO 8601 instant (``<name>_utc``), or as
both, which must then agree. Nothing is rounded: a bound that is no whole
millisecond is refused.

An instant needs an offset or ``Z``. ``naive="utc"`` is a compatibility policy
for historical files whose ``*_utc`` columns were written without one; it reads
them as UTC and counts them. The time zone of the computer is never used.
"""

from __future__ import annotations

import datetime as dt
import re
from typing import Literal

import numpy as np
import pandas as pd

from cortex2_engine.io.study_tables import (
    NULL_WORDS,
    StudyInputError,
    flag,
    rows_text,
)

NaivePolicy = Literal["reject", "utc"]
#: Bounds that every supported pandas version can show as a timestamp.
EARLIEST_MS = int(pd.Timestamp("1678-01-01").value // 1_000_000)
LATEST_MS = int(pd.Timestamp("2262-01-01").value // 1_000_000)

_EPOCH = dt.datetime(1970, 1, 1)
_MS = dt.timedelta(milliseconds=1)
_NUMBER = re.compile(r"[+-]?\d+(\.0*)?")
_ISO = re.compile(
    r"(\d{4}-\d{2}-\d{2})"
    r"(?:[T ](\d{2}:\d{2})(?::(\d{2})(?:\.(\d+))?)?\s?(Z|[+-]\d{2}(?::?\d{2})?)?)?"
)


class _BadTime(ValueError):
    """Why one cell is no usable time."""


def moment(value) -> tuple[str, int]:
    """Reads one cell as ``(kind, ms)``.

    ``date``: a calendar date without a time; ms is its midnight, read as UTC.
    ``instant``: a time with an offset. ``naive``: a time without one, read as
    UTC. Milliseconds are counted from 1970-01-01T00:00Z.
    """
    if isinstance(value, str):
        found = _ISO.fullmatch(value.strip())
        if found is None:
            raise _BadTime("not an ISO 8601 date or time")
        day, clock, seconds, fraction, offset = found.groups()
        try:
            when = dt.datetime.fromisoformat(f"{day}T{clock or '00:00'}")
            when += dt.timedelta(seconds=int(seconds or 0))
        except (ValueError, OverflowError):
            raise _BadTime("not a real date or time") from None
        if int(seconds or 0) > 59:
            raise _BadTime("not a real date or time")
        fraction = fraction or ""
        if fraction[3:].strip("0"):
            raise _BadTime("finer than a millisecond")
        ms = (when - _EPOCH) // _MS + int(fraction[:3].ljust(3, "0"))
        kind = "date" if clock is None else "naive" if offset is None else "instant"
        if offset and offset != "Z":
            digits = offset[1:].replace(":", "").ljust(4, "0")
            hours, minutes = int(digits[:2]), int(digits[2:])
            if hours > 23 or minutes > 59:
                raise _BadTime("not a real offset from UTC")
            sign = -1 if offset[0] == "-" else 1
            ms -= sign * (hours * 60 + minutes) * 60_000
    elif isinstance(value, dt.date) and not isinstance(value, dt.datetime):
        kind, ms = "date", (dt.datetime(*value.timetuple()[:3]) - _EPOCH) // _MS
    elif isinstance(value, (dt.datetime, np.datetime64)):  # Includes Timestamp.
        stamp = pd.Timestamp(value)
        kind = "naive"
        if stamp.tz is not None:
            kind, stamp = "instant", stamp.tz_convert("UTC").tz_localize(None)
        exact = stamp.to_datetime64()
        whole = exact.astype("datetime64[ms]")
        if whole != exact:
            raise _BadTime("finer than a millisecond")
        ms = int(whole.astype("int64"))
    else:
        raise _BadTime("not an ISO 8601 date or time")
    if not EARLIEST_MS <= ms < LATEST_MS:
        raise _BadTime("outside the years 1678 to 2261")
    return kind, ms


def _whole(value) -> int:
    """Reads one cell as whole milliseconds."""
    if isinstance(value, str):
        text = value.strip()
        if _NUMBER.fullmatch(text) is None:
            raise _BadTime("not a whole number of milliseconds")
        ms = int(text.split(".")[0])
    elif isinstance(value, (bool, np.bool_)):
        raise _BadTime("not a whole number of milliseconds")
    elif isinstance(value, (int, float, np.number)) and float(value).is_integer():
        ms = int(value)
    else:
        raise _BadTime("not a whole number of milliseconds")
    if not EARLIEST_MS <= ms < LATEST_MS:
        raise _BadTime("outside the years 1678 to 2261")
    return ms


def _each(table: pd.DataFrame, name: str, what: str, read, null_words=True) -> list:
    """Applies ``read`` to every value; bad cells are named by row and reason."""
    out, bad = [], {}
    for i, value in enumerate(table[name]):
        if value is None or (
            null_words
            and isinstance(value, str)
            and value.strip().lower() in NULL_WORDS
        ):
            out.append(None)
            continue
        try:
            out.append(read(value))
        except _BadTime as error:
            bad.setdefault(str(error), set()).add(i)
            out.append(None)
    if bad:
        reasons = "; ".join(
            f"{why} in {rows_text(i in where for i in range(len(table)))}"
            for why, where in bad.items()
        )
        raise StudyInputError(f"{name} in the {what} table is {reasons}.")
    return out


def moments(table: pd.DataFrame, name: str, what: str) -> list[tuple[str, int] | None]:
    """:func:`moment` of a column, None where the cell is missing."""
    return _each(table, name, what, moment)


def naive_text(name: str, what: str, rows: str) -> str:
    return (
        f"{name} in the {what} table has no offset from UTC in {rows}. Write Z or an "
        "offset such as -05:00, or a study date as YYYY-MM-DD without a time. If the "
        "times are known to be UTC, set "
        "naive_timestamps: utc."
    )


def endpoint(
    table: pd.DataFrame,
    name: str,
    what: str,
    *,
    naive: NaivePolicy = "reject",
) -> tuple[list[int | None], int]:
    """:func:`endpoint_cells`, with the number of converted cells only."""
    values, read_as_utc = endpoint_cells(table, name, what, naive=naive)
    return values, sum(read_as_utc)


def endpoint_cells(
    table: pd.DataFrame,
    name: str,
    what: str,
    *,
    naive: NaivePolicy = "reject",
) -> tuple[list[int | None], list[bool]]:
    """One endpoint in milliseconds, None where the table gives none.

    Args:
        name: The part before ``_ms`` and ``_utc``.
        naive: What an instant without an offset means.

    Returns:
        The values, and for each whether a time without an offset was read as
        UTC.

    Raises:
        StudyInputError: A value is no whole millisecond, lies outside the
            supported range or has no offset, or the two columns disagree.
    """
    n = len(table)
    numbers = instants = [None] * n
    loose = [False] * n
    if f"{name}_ms" in table:
        numbers = _each(table, f"{name}_ms", what, _whole)
    if f"{name}_utc" in table:
        found = moments(table, f"{name}_utc", what)
        loose = [f is not None and f[0] != "instant" for f in found]
        if any(loose) and naive != "utc":
            raise StudyInputError(naive_text(f"{name}_utc", what, rows_text(loose)))
        instants = [None if f is None else f[1] for f in found]
    differ = [
        a is not None and b is not None and a != b
        for a, b in zip(numbers, instants, strict=True)
    ]
    if any(differ):
        raise StudyInputError(
            f"{name}_ms and {name}_utc in the {what} table name different times in "
            f"{rows_text(differ)}. Correct or remove one of the columns."
        )
    values = [b if a is None else a for a, b in zip(numbers, instants, strict=True)]
    return values, loose


def check_order(start: list, end: list, what: str) -> None:
    """Refuses intervals that end at or before their start.

    Raises:
        StudyInputError: An interval with both ends has no positive length.
    """
    wrong = [
        a is not None and b is not None and b <= a
        for a, b in zip(start, end, strict=True)
    ]
    if any(wrong):
        raise StudyInputError(
            f"The {what} table holds an interval that does not end after it starts in "
            f"{rows_text(wrong)}. Intervals are half-open: [start, end)."
        )


def check_half_open(table: pd.DataFrame, start: list, end: list, what: str) -> None:
    """Refuses declared endpoints that are not half-open.

    ``start_inclusive`` and ``end_inclusive`` may be absent or missing, which
    means half-open. A row that says otherwise is not converted: that would
    move a bound without a record of it.

    Raises:
        StudyInputError: A given start is exclusive or a given end inclusive.
    """
    for name, values, meaning, fix in (
        ("start_inclusive", start, True, "the first millisecond that belongs to it"),
        ("end_inclusive", end, False, "the first millisecond after it"),
    ):
        wrong = [
            v is not None and said is not None and said != meaning
            for v, said in zip(values, flag(table, name, what), strict=True)
        ]
        if any(wrong):
            raise StudyInputError(
                f"{name} is {str(not meaning).lower()} in {rows_text(wrong)} of the "
                f"{what} table. Only half-open intervals are supported. Give {fix} "
                f"and set {name} to {str(meaning).lower()}."
            )


def ms_array(values: list) -> pd.array:
    return pd.array([pd.NA if v is None else int(v) for v in values], dtype="Int64")
